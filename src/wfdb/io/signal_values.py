"""Explicit representations of loaded WFDB signal values."""

import copy
import os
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
    unchanged. Use ``write`` to save a selected view.
    Construct results through ``read_signals``; ``dataclasses.replace``
    cannot construct one because it lacks the record needed for conversions.
    """

    signals: UniformSignals | ExpandedSignals
    metadata: RecordMetadata
    source_segments: tuple

    @property
    def source_header(self):
        """Return the immutable source header retained by the signal read."""
        return self._record.source_header

    @property
    def source_signal_header(self):
        """Return the source header defining selected channel indices."""
        return self._record.source_signal_header

    @property
    def source_selection(self):
        """Return the selection in source frame and channel coordinates."""
        return self._record.source_selection

    def __init__(self, *args, **kwargs) -> None:
        """Reserve construction for the reader, which supplies calibration."""
        raise TypeError("SignalRead objects are returned by read_signals")

    @classmethod
    def _create(cls, signals, metadata, source_segments, record, write_formats):
        """Build a result with the record needed for conversions and writing."""
        result = object.__new__(cls)
        object.__setattr__(result, "signals", signals)
        object.__setattr__(result, "metadata", metadata)
        object.__setattr__(result, "source_segments", source_segments)
        object.__setattr__(result, "_record", record)
        object.__setattr__(result, "_write_formats", write_formats)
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
        source = _record_with_digital_missing_markers(self)
        converted = source.dac(expanded=expanded, return_res=resolution)
        return _converted_read(self, converted, "physical")

    def to_digital(self) -> "SignalRead":
        """Return a new digital view, copying already digital values."""
        if self.signals.kind == "digital":
            values = _copy_signal_arrays(self.signals)
            return _converted_read(self, values, "digital")
        _require_calibration(self._record)
        expanded = isinstance(self.signals, ExpandedSignals)
        converted = self._record.adc(expanded=expanded)
        if expanded:
            mask = [np.isnan(values) for values in self.signals.values]
            if not any(np.any(channel_mask) for channel_mask in mask):
                mask = None
        else:
            mask = np.isnan(self.signals.values)
            if not np.any(mask):
                mask = None
        return _converted_read(self, converted, "digital", mask=mask)

    def to_legacy_record(self):
        """Return an independent ``Record`` for writing, copying all signal values."""
        source = (
            _record_with_digital_missing_markers(self)
            if self.signals.kind == "digital"
            else self._record
        )
        return copy.deepcopy(source)

    def write(
        self,
        path: str | os.PathLike,
        *,
        signal_alignment: str | None = None,
        formats: str | tuple[str, ...] | list[str] | None = None,
    ) -> None:
        """Write this selected view under a new record name.

        ``path`` is a local record stem, a supported writable cloud URI, or
        a local ``.wfdb`` archive path. The destination directory must exist
        for a local record stem. The selected values are written under the new
        record name without copying the loaded arrays during preparation.
        Encoding physical values may allocate converted digital arrays. The
        read result and its arrays are unchanged.

        The written record preserves the selected frames and channels. Physical
        values are subject to encoding precision, and a format change can
        change digital missing-value markers. The source file layout and bytes
        are not preserved. Flattened multi-segment data is written as one
        record. When a selected channel has nonzero skew, pass
        ``signal_alignment="aligned"`` for aligned values or ``"raw"`` for
        values that retain file skew. Already applied skew is not applied again.
        A short read made with ``signal_alignment="raw"`` cannot be written with
        nonzero skew because the selected arrays omit tail samples needed
        to preserve the aligned view.

        Parameters
        ----------
        path : str or os.PathLike
            Destination record stem or local ``.wfdb`` archive path. The
        basename must contain only letters, digits, hyphens, or
            underscores.
        signal_alignment : {"aligned", "raw"}, optional
            Alignment of the selected values. Required when any channel has
            nonzero skew. This does not shift samples. Either value has no
            effect when the record has no skew.
        formats : str or sequence of str, optional
            Target storage format for all channels or one format per channel.
            Required for digital channels whose loaded source segments do not
            establish one format. A format is also required for a channel
            absent from every loaded segment. Values must be supported WFDB
            storage formats.
        """
        from wfdb.io._cloud import is_cloud_path
        from wfdb.io._coreio import _split_path
        from wfdb.io.archive import is_archive_path

        destination = os.fspath(path)
        directory, name = _split_path(destination)
        if not name or name in (".", ".."):
            raise ValueError("path must name a destination record")

        archive = is_archive_path(destination)
        if archive:
            if is_cloud_path(destination):
                raise ValueError(
                    "Writing .wfdb archives to cloud storage is unsupported"
                )
            name = name[:-5]
            if not name:
                raise ValueError("path must name a destination record")
        elif name.lower().endswith((".hea", ".dat")):
            raise ValueError("path must be a record stem, not a .hea or .dat file")

        expanded = isinstance(self.signals, ExpandedSignals)
        from wfdb.io.record import _WriteModel

        source = copy.copy(self._record)
        if formats is None:
            selected_formats = self._write_formats
        elif isinstance(formats, str):
            selected_formats = (formats,) * self.metadata.n_signals
        elif isinstance(formats, (list, tuple)):
            selected_formats = tuple(formats)
        else:
            raise TypeError("formats must be a string or a sequence of strings")
        if len(selected_formats) != self.metadata.n_signals:
            raise ValueError("formats must have one entry per selected channel")
        if formats is not None:
            from wfdb.io._signal import WRITABLE_FMTS

            invalid = [
                (index, fmt)
                for index, fmt in enumerate(selected_formats)
                if fmt is not None and fmt not in WRITABLE_FMTS
            ]
            if invalid:
                details = ", ".join(
                    f"channel {index}: {fmt!r}" for index, fmt in invalid
                )
                raise ValueError(
                    "Unsupported target format(s): "
                    + details
                    + "; supported formats are "
                    + ", ".join(WRITABLE_FMTS)
                )
        if self.signals.kind == "digital":
            missing = [
                index for index, fmt in enumerate(selected_formats) if fmt is None
            ]
            if missing:
                raise ValueError(
                    "Digital write needs formats for channel(s) "
                    + ", ".join(map(str, missing))
                    + "; pass formats=... to SignalRead.write."
                )
        if formats is not None or self.signals.kind == "digital":
            source.fmt = list(selected_formats)
            files = source.file_name or [None] * len(selected_formats)
            formats_by_file = {}
            conflict = False
            for file, fmt in zip(files, selected_formats):
                if file in formats_by_file and formats_by_file[file] != fmt:
                    conflict = True
                    break
                formats_by_file[file] = fmt
            if conflict:
                source.file_name = [
                    f"channel_{index}.dat" for index in range(len(selected_formats))
                ]
        field = ("e_" if expanded else "") + (
            "p_signal" if self.signals.kind == "physical" else "d_signal"
        )
        setattr(
            source,
            field,
            list(self.signals.values) if expanded else self.signals.values,
        )
        model = _WriteModel.from_record(
            source, field, "expanded" if expanded else "uniform", signal_alignment
        )
        record = model.to_encoder_record(name)
        if archive:
            record.wrsamp(expanded=expanded, wfdb_archive=destination)
        else:
            record.wrsamp(expanded=expanded, write_dir=directory)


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


def _record_with_digital_missing_markers(read: SignalRead):
    """Fill a masked digital view with its target format's missing markers."""
    from wfdb.io._signal import _digi_nan

    record = read._record
    expanded = isinstance(read.signals, ExpandedSignals)
    arrays = read.signals.values if expanded else (read.signals.values,)
    if not any(
        isinstance(array, np.ma.MaskedArray) and np.any(array.mask) for array in arrays
    ):
        return record
    record = copy.copy(record)
    if expanded:
        record.e_d_signal = [
            array.filled(_digi_nan(record.fmt[channel]))
            for channel, array in enumerate(arrays)
        ]
    else:
        values = np.asarray(read.signals.values).copy()
        mask = np.ma.getmaskarray(read.signals.values)
        for channel, fmt in enumerate(record.fmt):
            values[mask[:, channel], channel] = _digi_nan(fmt)
        record.d_signal = values
    return record


def _converted_read(
    read: SignalRead, values, kind: SignalKind, mask=None
) -> SignalRead:
    """Build a converted view without changing the original record or arrays."""
    from wfdb.io.record import _LoadedSignalValues

    record = copy.copy(read._record)
    for name, value in vars(record).items():
        if isinstance(value, list):
            setattr(record, name, value.copy())
    expanded = isinstance(read.signals, ExpandedSignals)
    _LoadedSignalValues(values, kind == "physical", expanded).set_on_record(record)
    return _from_record(
        record, kind, expanded, mask=mask, write_formats=read._write_formats
    )


def _from_record(
    record, kind: SignalKind, expanded: bool, mask=None, write_formats=None
) -> SignalRead:
    """Select the one loaded form requested from a legacy Record."""
    field_name = ("e_" if expanded else "") + (
        "p_signal" if kind == "physical" else "d_signal"
    )
    values = getattr(record, field_name)
    if values is None:
        raise ValueError("No signal values were returned for the selected channels")
    if kind == "digital":
        if expanded:
            masks = mask if mask is not None else [np.ma.nomask] * len(values)
            values = [
                np.ma.array(array, mask=channel_mask, copy=False)
                for array, channel_mask in zip(values, masks)
            ]
        else:
            values = np.ma.array(
                values, mask=np.ma.nomask if mask is None else mask, copy=False
            )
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
    if write_formats is None:
        write_formats = tuple(record.fmt or [None] * record.n_sig)
    return SignalRead._create(
        signals,
        metadata,
        tuple(record.source_segments or ()),
        record,
        tuple(write_formats),
    )
