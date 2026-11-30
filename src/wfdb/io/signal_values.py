"""Explicit representations of loaded WFDB signal values."""

import copy
from dataclasses import dataclass
from typing import Literal

import numpy as np

from wfdb.io.metadata import RecordMetadata

SignalKind = Literal["physical", "digital"]


def _check_array(array: np.ndarray, kind: SignalKind, dimensions: int) -> None:
    """Check a loaded array's layout and numeric kind."""
    expected = "f" if kind == "physical" else "iu"
    if (
        kind not in ("physical", "digital")
        or not isinstance(array, np.ndarray)
        or array.ndim != dimensions
        or array.dtype.kind not in expected
    ):
        raise ValueError(f"{kind} signal values must be {dimensions}D numeric arrays")


@dataclass(frozen=True, eq=False)
class UniformSignals:
    """One value per channel per base frame, in a two-dimensional array.

    ``values`` has shape ``(n_frames, n_signals)``. Multi-frequency channels
    are smoothed to one value per frame, as with ``rdrecord`` by default.
    Physical values use a floating dtype and digital values an integer dtype.
    The array itself remains mutable.
    """

    values: np.ndarray
    kind: SignalKind

    def __post_init__(self) -> None:
        """Validate the uniform signal array."""
        _check_array(self.values, self.kind, 2)


@dataclass(frozen=True, eq=False)
class ExpandedSignals:
    """Every sample of each channel, in one array per channel.

    Channel ``i`` has ``n_frames * samples_per_frame[i]`` values. Its sample
    frequency is the record's base frequency times ``samples_per_frame[i]``.
    Physical values use a floating dtype and digital values an integer dtype.
    The arrays themselves remain mutable.
    """

    values: tuple[np.ndarray, ...]
    kind: SignalKind
    n_frames: int
    samples_per_frame: tuple[int, ...]

    def __post_init__(self) -> None:
        """Validate the per-channel arrays and frame counts."""
        if (
            self.n_frames < 0
            or len(self.values) != len(self.samples_per_frame)
            or any(
                isinstance(spf, bool) or not isinstance(spf, int) or spf < 1
                for spf in self.samples_per_frame
            )
        ):
            raise ValueError("Expanded signals need valid samples per frame")
        for values, spf in zip(self.values, self.samples_per_frame):
            _check_array(values, self.kind, 1)
            if len(values) != self.n_frames * spf:
                raise ValueError("Expanded signal length does not match frame count")


@dataclass(frozen=True, eq=False, init=False)
class SignalRead:
    """A selected record view with exactly one loaded signal representation.

    ``metadata`` describes the returned frame and channel selection. For a
    flattened multi-segment read, ``source_segments`` identifies the source
    segments. Conversions return another ``SignalRead`` and leave this one
    unchanged. Use ``to_legacy_record`` to write with the existing WFDB writer.
    Construct results through ``read_signal_values``; ``dataclasses.replace``
    cannot construct one because it lacks the record needed for conversions.
    """

    signals: UniformSignals | ExpandedSignals
    metadata: RecordMetadata
    source_segments: tuple

    def __init__(self, *args, **kwargs) -> None:
        """Reserve construction for the reader, which supplies calibration."""
        raise TypeError("SignalRead objects are returned by read_signal_values")

    @classmethod
    def _create(cls, signals, metadata, source_segments, record):
        """Build a result with the record needed for conversions and writing."""
        result = object.__new__(cls)
        object.__setattr__(result, "signals", signals)
        object.__setattr__(result, "metadata", metadata)
        object.__setattr__(result, "source_segments", source_segments)
        object.__setattr__(result, "_record", record)
        return result

    def to_physical(self, resolution: int = 64) -> "SignalRead":
        """Return a new physical view, using calibration when needed.

        Already physical values are copied and cast to ``resolution``.

        Parameters
        ----------
        resolution : {16, 32, 64}, optional
            Number of bits in the returned floating values.
        """
        if isinstance(resolution, bool) or resolution not in (16, 32, 64):
            raise ValueError("resolution must be 16, 32, or 64 for physical values")
        if self.signals.kind == "physical":
            values = _copy_signal_arrays(self.signals, f"float{resolution}")
            return _converted_read(self, values, "physical")
        _require_calibration(self._record)
        expanded = isinstance(self.signals, ExpandedSignals)
        converted = self._record.dac(expanded=expanded, return_res=resolution)
        return _converted_read(self, converted, "physical")

    def to_digital(self) -> "SignalRead":
        """Return a new digital view, copying already digital values."""
        if self.signals.kind == "digital":
            values = _copy_signal_arrays(self.signals)
            return _converted_read(self, values, "digital")
        _require_calibration(self._record)
        expanded = isinstance(self.signals, ExpandedSignals)
        converted = self._record.adc(expanded=expanded)
        return _converted_read(self, converted, "digital")

    def to_legacy_record(self):
        """Return an independent ``Record`` for writing, copying all signal values."""
        return copy.deepcopy(self._record)


def _copy_signal_arrays(signals, dtype=None):
    """Copy uniform or per-channel arrays, optionally changing float width."""

    def copy_array(values):
        return values.copy() if dtype is None else values.astype(dtype, copy=True)

    if isinstance(signals, ExpandedSignals):
        return [copy_array(values) for values in signals.values]
    return copy_array(signals.values)


def _require_calibration(record) -> None:
    """Explain which channels cannot be converted with one calibration."""
    missing = []
    for channel in range(record.n_sig):
        fields = [
            field
            for field in ("fmt", "adc_gain", "baseline")
            if getattr(record, field) is None or getattr(record, field)[channel] is None
        ]
        if fields:
            name = record.sig_name[channel] if record.sig_name is not None else None
            label = f"{channel} ({name})" if name else str(channel)
            missing.append(f"{label}: {', '.join(fields)}")
    if missing:
        raise ValueError(
            "Cannot convert signal values; missing channel fields: "
            + "; ".join(missing)
        )


def _converted_read(read: SignalRead, values, kind: SignalKind) -> SignalRead:
    """Build a converted view without changing the original record or arrays."""
    from wfdb.io.record import _LoadedSignalValues

    record = copy.copy(read._record)
    for name, value in vars(record).items():
        if isinstance(value, list):
            setattr(record, name, value.copy())
    expanded = isinstance(read.signals, ExpandedSignals)
    _LoadedSignalValues(values, kind == "physical", expanded).set_on_record(record)
    return _from_record(record, kind, expanded)


def _from_record(record, kind: SignalKind, expanded: bool) -> SignalRead:
    """Select the one loaded form requested from a legacy Record."""
    field_name = ("e_" if expanded else "") + (
        "p_signal" if kind == "physical" else "d_signal"
    )
    values = getattr(record, field_name)
    if values is None:
        raise ValueError("No signal values were returned for the selected channels")
    if expanded:
        spf = record.samps_per_frame
        signals = ExpandedSignals(
            tuple(values),
            kind,
            record.sig_len,
            tuple(1 if x is None else x for x in spf),
        )
    else:
        signals = UniformSignals(values, kind)
    metadata = record.metadata
    return SignalRead._create(
        signals, metadata, tuple(record.source_segments or ()), record
    )
