"""Explicit representations of loaded WFDB signal values."""

import copy
from dataclasses import dataclass, field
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


@dataclass(frozen=True, eq=False)
class SignalRead:
    """A selected record view with exactly one loaded signal representation.

    ``metadata`` describes the returned frame and channel selection. For a
    flattened multi-segment read, ``source_segments`` identifies the source
    segments. Conversions return another ``SignalRead`` and leave this one
    unchanged. Use ``to_legacy_record`` to write with the existing WFDB writer.
    """

    signals: UniformSignals | ExpandedSignals
    metadata: RecordMetadata
    source_segments: tuple = ()
    _record: object = field(repr=False, compare=False, default=None)

    def to_physical(self, return_res: int = 64) -> "SignalRead":
        """Return a physical view using this record's channel calibration."""
        if self.signals.kind == "physical":
            return self
        expanded = isinstance(self.signals, ExpandedSignals)
        converted = self._record.dac(expanded=expanded, return_res=return_res)
        return _converted_read(self, converted, "physical")

    def to_digital(self) -> "SignalRead":
        """Return a digital view using this record's channel calibration."""
        if self.signals.kind == "digital":
            return self
        expanded = isinstance(self.signals, ExpandedSignals)
        converted = self._record.adc(expanded=expanded)
        return _converted_read(self, converted, "digital")

    def to_legacy_record(self):
        """Return an independent ``Record`` for existing writing methods."""
        return copy.deepcopy(self._record)


def _converted_read(read: SignalRead, values, kind: SignalKind) -> SignalRead:
    """Build a converted view without changing the original record or arrays."""
    from wfdb.io.record import _LoadedSignalValues

    record = copy.copy(read._record)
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
    return SignalRead(signals, metadata, tuple(record.source_segments or ()), record)
