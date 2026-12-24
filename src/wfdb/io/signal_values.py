"""Explicit representations of loaded WFDB signal values."""

import copy
import datetime
import operator
import os
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Literal

import numpy as np

from wfdb.io.metadata import RecordMetadata

if TYPE_CHECKING:
    from wfdb.io.annotation import Annotation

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
    Physical values use a floating dtype and NaN for missing samples. Digital
    values use an integer masked array; masked positions are missing samples.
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
    Physical values use a floating dtype and NaN for missing samples. Digital
    values use one integer masked array per channel; masked positions are
    missing samples. The arrays themselves remain mutable.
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


_LEGACY_RECORD_ATTRIBUTE_HINTS = {
    "p_signal": "use data.signals.values with kind='physical' and layout='uniform'",
    "d_signal": "use data.signals.values with kind='digital' and layout='uniform'",
    "e_p_signal": "use data.signals.values with kind='physical' and layout='expanded'",
    "e_d_signal": "use data.signals.values with kind='digital' and layout='expanded'",
    "fs": "use data.metadata.fs",
    "sig_name": "use [s.name for s in data.metadata.signals]",
    "n_sig": "use data.metadata.n_signals",
    "sig_len": "use data.metadata.n_frames",
    "units": "use [s.units for s in data.metadata.signals]",
    "adc_gain": "use [s.adc_gain for s in data.metadata.signals]",
    "baseline": "use [s.baseline for s in data.metadata.signals]",
    "fmt": "use [s.storage.format for s in data.metadata.channels]",
    "comments": "use data.metadata.comments",
    "base_date": "use data.metadata.base_date",
    "base_time": "use data.metadata.base_time",
    "wrsamp": "use data.write(path) or write_record(path, data)",
    "adc": "use data.to_digital()",
    "dac": "use data.to_physical()",
}


@dataclass(frozen=True, eq=False, init=False)
class RecordData:
    """A selected record view with exactly one loaded signal representation.

    ``metadata`` describes the returned frame and channel selection. For a
    flattened multi-segment read, ``source_segments`` identifies the source
    segments. Conversions return another ``RecordData`` and leave this one
    unchanged. Use ``write`` to save the selected values.
    Construct results through ``read_record`` or ``read_segments``. Use
    ``select``, ``with_values``, ``with_channels``, ``with_comments``, and
    ``shift_time`` for validated edits; ``dataclasses.replace`` cannot
    construct a complete result with source provenance.
    """

    signals: UniformSignals | ExpandedSignals
    metadata: RecordMetadata
    source_segments: tuple

    @property
    def source_header(self):
        """Return the immutable source header retained by the signal read."""
        if self._model is not None:
            from wfdb.io.headers import _from_parsed_header

            return _from_parsed_header(self._model.source_header)
        return self._record.source_header

    @property
    def source_signal_header(self):
        """Return the source header defining selected channel indices."""
        if self._model is not None:
            if self._model.source_signal_header is None:
                from wfdb.io._header import _ParsedSingleSegmentHeader

                if isinstance(self._model.source_header, _ParsedSingleSegmentHeader):
                    return self.source_header
                return None
            from wfdb.io.headers import _from_parsed_header

            return _from_parsed_header(self._model.source_signal_header)
        return self._record.source_signal_header

    @property
    def source_selection(self):
        """Return the selection in source frame and channel coordinates."""
        if self._model is not None:
            from wfdb.io.record import SourceSelection

            return SourceSelection(
                self._model.source_start,
                self._model.source_stop,
                self._model.source_channels,
            )
        return self._record.source_selection

    @property
    def _record(self):
        """Materialize a compatibility Record only for legacy operations."""
        if self._model is not None:
            return self._model.to_record(self.signals.values)
        return self._record_adapter

    def __init__(self, *args, **kwargs) -> None:
        """Reserve construction for the reader, which supplies calibration."""
        raise TypeError(
            "RecordData objects are returned by read_record or read_segments"
        )

    def __getattr__(self, name: str):
        """Explain where common mutable Record fields moved in 6.0."""
        if hint := _LEGACY_RECORD_ATTRIBUTE_HINTS.get(name):
            raise AttributeError(f"RecordData has no attribute {name!r}; {hint}")
        raise AttributeError(f"RecordData has no attribute {name!r}")

    def plot(self, annotation=None, **kwargs):
        """Plot this record and optional annotations.

        Parameters
        ----------
        annotation : Annotation, optional
            Annotations to overlay on the signal channels.
        **kwargs
            Plot options accepted by ``plot_wfdb``, including
            ``time_units``, ``title``, and ``return_fig``.

        Returns
        -------
        matplotlib.figure.Figure or None
            The figure when ``return_fig=True``; otherwise show the plot.
        """
        from wfdb.plot.plot import plot_wfdb

        return plot_wfdb(record=self, annotation=annotation, **kwargs)

    def __setstate__(self, state: dict) -> None:
        """Load saved reads that predate the private reader model."""
        restored = dict(state)
        if "_model" not in restored:
            restored["_model"] = None
            if "_record" in restored:
                restored["_record_adapter"] = restored.pop("_record")
        self.__dict__.update(restored)

    @classmethod
    def _create(
        cls, signals, metadata, source_segments, record, write_formats, model=None
    ):
        """Build a result with the record needed for conversions and writing."""
        result = object.__new__(cls)
        object.__setattr__(result, "signals", signals)
        object.__setattr__(result, "metadata", metadata)
        object.__setattr__(result, "source_segments", source_segments)
        object.__setattr__(result, "_record_adapter", record)
        object.__setattr__(result, "_model", model)
        object.__setattr__(result, "_write_formats", write_formats)
        object.__setattr__(result, "_edited_values", False)
        return result

    def to_physical(self, resolution: int = 64) -> "RecordData":
        """Return a new physical view, using calibration when needed.

        Already physical values are copied and cast to ``resolution``.
        Masked digital samples become physical NaNs, including formats with
        no reserved digital missing-sample value.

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
        if self._model is not None and self._model.source_layout == "variable":
            # A layout header declares logical calibration but no storage
            # format. Convert masked, rescaled values without asking Record
            # for a format that this selected view cannot have.
            values = _variable_digital_to_physical(self, resolution)
            return _converted_read(self, values, "physical")
        record = self._record
        _require_calibration(record)
        expanded = isinstance(self.signals, ExpandedSignals)
        source = _record_with_digital_missing_markers(
            self, record, allow_markerless=True
        )
        converted = source.dac(expanded=expanded, return_res=resolution)
        _restore_unmasked_marker_values(self, converted, expanded, record)
        if expanded:
            for result, values in zip(converted, self.signals.values):
                result[np.ma.getmaskarray(values)] = np.nan
        else:
            converted[np.ma.getmaskarray(self.signals.values)] = np.nan
        return _converted_read(self, converted, "physical")

    def to_digital(self) -> "RecordData":
        """Return a new digital view, copying already digital values.

        Physical NaNs become masked digital samples.
        """
        if self.signals.kind == "digital":
            values = _copy_signal_arrays(self.signals)
            mask = (
                [array.mask for array in values]
                if isinstance(self.signals, ExpandedSignals)
                else values.mask
            )
            return _converted_read(self, values, "digital", mask=mask)
        record = self._record
        _require_calibration(record)
        expanded = isinstance(self.signals, ExpandedSignals)
        if expanded:
            mask = [np.isnan(values) for values in self.signals.values]
            if not any(np.any(channel_mask) for channel_mask in mask):
                mask = None
        else:
            mask = np.isnan(self.signals.values)
            if not np.any(mask):
                mask = None
        source = record
        if mask is not None:
            from wfdb.io._signal import _digi_nan

            channels = mask if expanded else mask.T
            if any(
                np.any(missing) and _digi_nan(fmt) is None
                for missing, fmt in zip(channels, record.fmt)
            ):
                source = copy.copy(record)
                if expanded:
                    source.e_p_signal = [values.copy() for values in record.e_p_signal]
                    for channel, missing in enumerate(mask):
                        if np.any(missing) and _digi_nan(record.fmt[channel]) is None:
                            source.e_p_signal[channel][missing] = (
                                -record.baseline[channel] / record.adc_gain[channel]
                            )
                else:
                    source.p_signal = record.p_signal.copy()
                    for channel, missing in enumerate(mask.T):
                        if np.any(missing) and _digi_nan(record.fmt[channel]) is None:
                            source.p_signal[missing, channel] = (
                                -record.baseline[channel] / record.adc_gain[channel]
                            )
        converted = source.adc(expanded=expanded)
        return _converted_read(self, converted, "digital", mask=mask)

    def to_legacy_record(self):
        """Return an independent ``Record`` with legacy digital markers.

        Legacy records cannot distinguish an unmasked value equal to a format's
        missing marker from a gap, so that value becomes a gap in the result.
        A masked digital channel in a format without a missing marker raises
        ``ValueError`` because a legacy ``Record`` cannot represent its gaps.
        """
        source = (
            _record_with_digital_missing_markers(self)
            if self.signals.kind == "digital"
            else self._record
        )
        return copy.deepcopy(source)

    def select(
        self,
        *,
        start: int = 0,
        stop: int | None = None,
        channels: list[int] | tuple[int, ...] | None = None,
        channel_names: list[str] | tuple[str, ...] | None = None,
    ) -> "RecordData":
        """Return a copy of selected frames and channels from current values.

        ``start`` and exclusive ``stop`` are relative to this loaded view;
        channel indices also refer to this view. Source provenance remains in
        the original record's coordinates. The result does not share signal
        arrays or masks with this object.

        Parameters
        ----------
        start, stop : int, optional
            First and exclusive last frame in the current loaded view.
        channels : sequence of int, optional
            Distinct channel indices in the current loaded view.
        channel_names : sequence of str, optional
            Names that uniquely identify loaded channels. Cannot be combined
            with ``channels``.

        Returns
        -------
        RecordData
            An independent selected result.
        """
        from wfdb.io._record_data_edits import select_record_data

        return select_record_data(self, start, stop, channels, channel_names)

    def with_values(self, values, *, missing: str | None = None) -> "RecordData":
        """Return a copy with replacement values of the same kind and layout.

        Replacement arrays must match the current frame and channel shape.
        Physical values must be floating arrays, with NaN for missing samples.
        Digital values must be integer masked arrays, or plain integer arrays
        with ``missing="none"``. The result copies the arrays and masks.
        Digital values are checked against each channel's known format;
        channels without one target format are checked when written.
        Calibration and source provenance are retained; header checksums and
        initial values are cleared because they describe previous samples.

        Parameters
        ----------
        values : ndarray or sequence of ndarray
            Replacement array for uniform layout, or one array per channel
            for expanded layout.
        missing : {"none"}, optional
            Required for plain digital arrays to declare that no samples are
            missing. Omit for physical or masked digital arrays.

        Returns
        -------
        RecordData
            An independent result with the replacement samples.
        """
        from wfdb.io._record_data_edits import replace_record_values

        return replace_record_values(self, values, missing)

    def with_channels(
        self,
        *,
        names: list[str] | tuple[str, ...] | None = None,
        units: list[str] | tuple[str, ...] | None = None,
    ) -> "RecordData":
        """Return a copy with corrected channel names or unit labels.

        Each supplied sequence must contain one value per loaded channel.
        WFDB's signal description is exposed as the channel name; there is
        no separate description field. Unit changes correct the label only:
        they do not rescale samples or change gain and baseline. The original
        source header remains available as provenance.

        Parameters
        ----------
        names : sequence of str, optional
            Complete, unique channel names in printable Unicode. Internal
            spaces are allowed.
        units : sequence of str, optional
            Complete unit labels in printable Unicode, with no whitespace.

        Returns
        -------
        RecordData
            An independent result with the corrected channel metadata.
        """
        from wfdb.io._record_data_edits import replace_record_channel_metadata

        return replace_record_channel_metadata(self, names, units)

    def with_calibration(
        self,
        *,
        adc_gain: list[float] | tuple[float, ...],
        baseline: list[int] | tuple[int, ...],
        mode: Literal["rescale", "reinterpret"],
    ) -> "RecordData":
        """Return digital data with a validated per-channel calibration.

        ``mode="rescale"`` changes the integers to preserve their physical
        values under the new gain and baseline. It requires a known current
        calibration for every channel. Conversion uses WFDB's existing ADC
        rounding rule (nearest integer, with ties to even). Values that do not
        fit their known storage formats or the loaded integer dtype are
        rejected immediately; the dtype is never silently widened.
        ``mode="reinterpret"`` keeps the integers and changes the physical
        values they represent. Both modes copy the arrays and masks, retain
        source provenance, and leave this object unchanged. Use write options
        to choose calibration when writing physical data.

        Parameters
        ----------
        adc_gain : sequence of float
            One positive finite gain per loaded channel.
        baseline : sequence of int
            One signed 32-bit baseline per loaded channel.
        mode : {"rescale", "reinterpret"}
            Whether to preserve physical values or digital integers.

        Returns
        -------
        RecordData
            An independent result with the requested calibration.
        """
        from wfdb.io._record_data_edits import replace_record_calibration

        return replace_record_calibration(self, adc_gain, baseline, mode)

    def with_comments(self, comments: list[str] | tuple[str, ...]) -> "RecordData":
        """Return a copy with replacement record comments.

        The comments belong to the selected view. The source header remains
        available as provenance, and the signal arrays are copied.

        Parameters
        ----------
        comments : sequence of str
            Complete replacement comments in printable Unicode, without line
            breaks or tabs. Edge spaces and ``#`` characters are preserved.

        Returns
        -------
        RecordData
            An independent result with the replacement comments.
        """
        from wfdb.io._record_data_edits import replace_record_comments

        return replace_record_comments(self, comments)

    def shift_time(self, delta: datetime.timedelta) -> "RecordData":
        """Return a copy with its selected start date or time shifted.

        A complete date and time shift together. A time without a date wraps
        within the day; whole days in ``delta`` have no visible effect. A date
        without a time accepts whole-day shifts only and gains a midnight
        time, because WFDB cannot write a date without a time. The original
        ``source_header`` keeps its timestamp, while a written header uses the
        shifted one. This method does not change comments, annotations, or
        counter fields; comments that identify someone need a separate edit.
        The returned arrays and masks are independent of this object.

        Parameters
        ----------
        delta : datetime.timedelta
            Signed amount to add to the selected start date or time.

        Returns
        -------
        RecordData
            An independent result with the shifted selected start.
        """
        from wfdb.io._record_data_edits import shift_record_time

        return shift_record_time(self, delta)

    def write(
        self,
        path: str | os.PathLike,
        *,
        signal_alignment: str | None = None,
        formats: str | tuple[str, ...] | list[str] | None = None,
        adc_gain: list[float] | tuple[float, ...] | None = None,
        baseline: list[int] | tuple[int, ...] | None = None,
        annotations: "Mapping[str, Annotation] | None" = None,
        header_encoding: str = "classic",
    ) -> None:
        """Write this selected view under a new record name.

        ``path`` is a local record stem, a supported writable cloud URI, or
        a local ``.wfdb`` archive path. The destination directory must exist
        for a local record stem. This method prepares private write state from
        the current metadata and selected values. Preparation shares the loaded
        signal arrays; encoding may allocate converted arrays. The read result
        and its arrays are unchanged.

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
            establish one format. Values must fit the target format, excluding
            its reserved missing-sample marker. Masked values require a target
            format that has a missing-sample marker.
        adc_gain : sequence of float, optional
            Positive finite gain for each physical channel. Provide together
            with ``baseline``. Digital values already have calibration; use
            ``with_calibration`` to change it.
        baseline : sequence of int, optional
            Signed 32-bit baseline for each physical channel. Provide together
            with ``adc_gain``.
        annotations : mapping of str to Annotation, optional
            Annotation files to write with the record, by annotator name, such
            as ``{"atr": annotation}``. Each is written as a file named after
            the record with the annotator as its extension, such as
            ``100.atr``: in the archive for a ``.wfdb`` path, or next to the
            header file otherwise. Every annotation is checked before any file
            is written. Sample numbers must be relative to the start of the
            values written: read the annotations of a selection with
            ``relative_samples=True``. An archive is saved only if everything
            is written; separate files are written one at a time.

        Examples
        --------
        Store a selection of record 100 and its annotations in one archive:

        >>> import wfdb
        >>> record = wfdb.read_record("sample-data/100", stop=2000,
        ...                           layout="uniform")
        >>> annotations = wfdb.read_annotations("sample-data/100.atr",
        ...                                     stop=2000)
        >>> record.write("copy.wfdb", annotations={"atr": annotations})
        """
        if self.metadata.n_signals == 0:
            raise ValueError("Cannot write a RecordData with no selected channels")
        calibration = _write_calibration(self, adc_gain, baseline)
        (
            destination,
            directory,
            name,
            archive,
            expanded,
            selected_formats,
            source,
            inferred_calibration,
        ) = _prepare_signal_read_write(
            self, path, formats, calibration_override=calibration is not None
        )
        if calibration is not None:
            if any(fmt is None for fmt in selected_formats):
                raise ValueError(
                    "physical calibration needs an unambiguous target format "
                    "for every channel; pass formats=..."
                )
            source.adc_gain = list(calibration[0])
            source.baseline = list(calibration[1])
        from wfdb.io.record import _write_model_and_annotations, _WriteModel

        field = ("e_" if expanded else "") + (
            "p_signal" if self.signals.kind == "physical" else "d_signal"
        )
        values = self.signals.values
        if self.signals.kind == "digital":
            values = _digital_values_for_write(values, selected_formats, expanded)
        setattr(source, field, list(values) if expanded else values)
        model = _WriteModel.from_record(
            source, field, "expanded" if expanded else "uniform", signal_alignment
        )
        if calibration is None and self._model is not None:
            model.uncalibrated_channels = tuple(
                index
                for index, signal in enumerate(self._model.selected_header.signals)
                if getattr(signal, "uncalibrated", False)
                # A zero gain in the written header is decoded as 200.
                and (not inferred_calibration or model.adc_gain[index] == 200.0)
            )
        _write_model_and_annotations(
            model,
            name,
            directory,
            destination[: -len(".wfdb")] if archive else destination,
            destination if archive else None,
            annotations,
            derive_features=False,
            refresh_features=True,
            signed_checksums=True,
            formats_explicit=formats is not None,
            header_encoding=header_encoding,
        )


# Keep this historical class path after the public aliases are removed in 6.0.
# Pickles saved before the rename use it, and unpickling must stay warning-free.
SignalRead = RecordData


def _validated_channel_calibration(adc_gain, baseline, count):
    """Validate complete gains and baselines shared by RecordData operations."""
    if not isinstance(adc_gain, (list, tuple)) or len(adc_gain) != count:
        raise ValueError("adc_gain must contain one value per loaded channel")
    if not isinstance(baseline, (list, tuple)) or len(baseline) != count:
        raise ValueError("baseline must contain one value per loaded channel")
    gains = []
    offsets = []
    for index, (gain, offset) in enumerate(zip(adc_gain, baseline, strict=True)):
        if isinstance(gain, (bool, np.bool_)) or not isinstance(
            gain, (int, float, np.integer, np.floating)
        ):
            raise ValueError(f"adc_gain[{index}] must be a positive finite number")
        try:
            gain = float(gain)
        except OverflowError as error:
            raise ValueError(
                f"adc_gain[{index}] must be a positive finite number"
            ) from error
        if not np.isfinite(gain) or gain <= 0:
            raise ValueError(f"adc_gain[{index}] must be a positive finite number")
        if isinstance(offset, (bool, np.bool_)):
            raise ValueError(f"baseline[{index}] must be a signed 32-bit integer")
        try:
            offset = operator.index(offset)
        except TypeError as error:
            raise ValueError(
                f"baseline[{index}] must be a signed 32-bit integer"
            ) from error
        if not -(2**31) <= offset <= 2**31 - 1:
            raise ValueError(f"baseline[{index}] must be a signed 32-bit integer")
        gains.append(gain)
        offsets.append(int(offset))
    return tuple(gains), tuple(offsets)


def _write_calibration(read, adc_gain, baseline):
    """Validate paired calibration for a physical RecordData write."""
    if adc_gain is None and baseline is None:
        return None
    if read.signals.kind != "physical":
        raise ValueError(
            "adc_gain and baseline write options apply only to physical "
            "RecordData; use with_calibration for digital values"
        )
    if (adc_gain is None) != (baseline is None):
        raise ValueError("adc_gain and baseline must be provided together")
    return _validated_channel_calibration(adc_gain, baseline, read.metadata.n_signals)


def _prepare_signal_read_write(read, path, formats, *, calibration_override=False):
    """Prepare the destination, formats, and selected source for writing."""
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
            raise ValueError("Writing .wfdb archives to cloud storage is unsupported")
        name = name[:-5]
        if not name:
            raise ValueError("path must name a destination record")
    elif name.lower().endswith((".hea", ".dat")):
        raise ValueError("path must be a record stem, not a .hea or .dat file")

    expanded = isinstance(read.signals, ExpandedSignals)
    selected_formats = _select_write_formats(read, formats)
    source = copy.copy(read._record)
    inferred = (
        formats is None
        and not calibration_override
        and read.signals.kind == "physical"
        and read._model is not None
        and read._model.source_layout == "variable"
        and read._model.loaded_source_channels is not None
        and any(
            values is None or any(value is None for value in values)
            for values in (source.fmt, source.adc_gain, source.baseline)
        )
    )
    if inferred:
        selected_formats, source.adc_gain, source.baseline = (
            _infer_flattened_physical_calibration(read, source, selected_formats)
        )
    if (
        formats is not None
        or read.signals.kind == "digital"
        or calibration_override
        or inferred
    ):
        source.fmt = list(selected_formats)
        files = source.file_name or [None] * len(selected_formats)
        formats_by_file = {}
        for file, fmt in zip(files, selected_formats):
            if file in formats_by_file and formats_by_file[file] != fmt:
                source.file_name = [
                    f"channel_{index}.dat" for index in range(len(selected_formats))
                ]
                break
            formats_by_file[file] = fmt
    return (
        destination,
        directory,
        name,
        archive,
        expanded,
        selected_formats,
        source,
        inferred,
    )


def _infer_flattened_physical_calibration(read: RecordData, source, formats):
    """Choose write calibration separately for each variable-layout channel."""
    from wfdb.io import _signal
    from wfdb.io.record import _write_adc_params

    model = read._model
    layout_signals = model.source_signal_header.signals
    segment_names = {segment.name for segment in model.source_segments}
    calibrations = defaultdict(set)
    for name, header in model.segment_headers:
        if name in segment_names:
            for signal in header.signals:
                calibration = (
                    (None, None)
                    if signal.uncalibrated
                    else (signal.adc_gain, signal.baseline)
                )
                calibrations[signal.sig_name].add(calibration)

    channels = read.signals.values
    if not model.expanded:
        channels = channels.T
    target_formats, gains, baselines = [], [], []
    for index, (channel, fmt) in enumerate(zip(channels, formats, strict=True)):
        write_format = fmt if fmt in _signal.WRITABLE_FMTS else "32"
        gain = source.adc_gain[index] if source.adc_gain is not None else None
        baseline = source.baseline[index] if source.baseline is not None else None
        layout = layout_signals[model.loaded_source_channels[index]]
        # A mismatch in one channel can clear a field from the entire
        # flattened header. Recover agreement from the loaded segments.
        original = calibrations[layout.sig_name]
        if (gain is None or baseline is None) and len(original) == 1:
            ((gain, baseline),) = original

        layout_gain = None if layout.uncalibrated else layout.adc_gain
        candidates = [
            (write_format, gain, baseline),
            (write_format, layout_gain, layout.baseline),
        ]
        if write_format != "32":
            candidates.append(("32", layout_gain, layout.baseline))

        for target, gain, baseline in candidates:
            if (
                gain is None
                or not (np.isfinite(gain) and gain > 0)
                or baseline is None
                or not _signal.MIN_I32 <= baseline <= _signal.MAX_I32
            ):
                continue
            try:
                _validate_physical_values_for_write(
                    [channel], [target], [gain], [baseline], expanded=True
                )
            except ValueError:
                continue
            break
        else:
            target = "32"
            [gain], [baseline] = _write_adc_params([channel], [target], expanded=True)
        target_formats.append(target)
        gains.append(gain)
        baselines.append(baseline)
    return tuple(target_formats), gains, baselines


def _select_write_formats(read: RecordData, formats):
    """Validate explicit formats or use unambiguous source channel formats."""
    from wfdb.io._signal import WRITABLE_FMTS

    if formats is None:
        selected = read._write_formats
    elif isinstance(formats, str):
        selected = (formats,) * read.metadata.n_signals
    elif isinstance(formats, (list, tuple)):
        selected = tuple(formats)
    else:
        raise TypeError("formats must be a string or a sequence of strings")
    if len(selected) != read.metadata.n_signals:
        raise ValueError("formats must have one entry per selected channel")
    if formats is not None:
        invalid = [
            (index, fmt)
            for index, fmt in enumerate(selected)
            if fmt not in WRITABLE_FMTS
        ]
        if invalid:
            details = ", ".join(f"channel {index}: {fmt!r}" for index, fmt in invalid)
            raise ValueError(
                "Unsupported target format(s): "
                + details
                + "; supported formats are "
                + ", ".join(WRITABLE_FMTS)
            )
    if read.signals.kind == "digital":
        missing = [index for index, fmt in enumerate(selected) if fmt is None]
        if missing:
            raise ValueError(
                "Digital write needs formats for channel(s) "
                + ", ".join(map(str, missing))
                + "; pass formats=... to RecordData.write."
            )
    return selected


def _digital_values_for_write(values, formats, expanded):
    """Validate digital samples and fill gaps with target-format markers."""
    from wfdb.io import _signal

    def encode(array, fmt):
        marker = _signal._digi_nan(fmt)
        mask = array.mask
        data = np.asarray(array)
        valid = data if mask is np.ma.nomask else data[~mask]
        if valid.size:
            smallest, largest = np.min(valid), np.max(valid)
            if marker is not None and smallest == marker:
                raise ValueError(
                    f"Unmasked digital value collides with format {fmt}'s "
                    f"missing marker {marker}"
                )
            lower, upper = _signal.SAMPLE_VALUE_RANGE[fmt]
            valid_lower = lower + 1 if marker == lower else lower
            if smallest < valid_lower or largest > upper:
                raise ValueError(
                    f"Unmasked digital values exceed format {fmt}'s "
                    f"valid range {valid_lower} to {upper}"
                )
        if mask is np.ma.nomask or not np.any(mask):
            return data
        if marker is None:
            raise ValueError(
                f"format {fmt} is not writable and has no missing-sample marker; "
                "choose a writable format that can store missing samples"
            )
        dtype = np.promote_types(data.dtype, np.min_scalar_type(marker))
        filled = data.astype(dtype, copy=True)
        filled[mask] = marker
        return filled

    if expanded:
        return tuple(encode(array, fmt) for array, fmt in zip(values, formats))
    if len(set(formats)) == 1:
        return encode(values, formats[0])
    columns = [encode(values[:, channel], fmt) for channel, fmt in enumerate(formats)]
    return np.column_stack(columns)


def _validate_encoded_digital_values_for_write(values, formats, expanded):
    """Check encoded samples before any header or signal file is created.

    An in-range reserved marker is allowed here: digital ``Record`` values
    use it for missing samples, and masked modern values have already been
    encoded with their target format's marker.
    """
    from wfdb.io import _signal

    channels = values if expanded else values.T
    for index, (channel, fmt) in enumerate(zip(channels, formats, strict=True)):
        if fmt == "0":
            continue
        if fmt not in _signal.SAMPLE_VALUE_RANGE:
            raise ValueError(f"digital channel {index} needs a writable format")
        if not channel.size:
            continue
        lower, upper = _signal.SAMPLE_VALUE_RANGE[fmt]
        if np.min(channel) < lower or np.max(channel) > upper:
            raise ValueError(
                f"digital channel {index} exceeds format {fmt}'s "
                f"allowed range {lower} to {upper}"
            )


def _validate_physical_values_for_write(values, formats, adc_gain, baseline, expanded):
    """Check calibrated physical values before integer conversion or writing."""
    from wfdb.io import _signal

    channels = values if expanded else values.T
    for index, (channel, fmt, gain, offset) in enumerate(
        zip(channels, formats, adc_gain, baseline, strict=True)
    ):
        # Positive gain and rounding are monotone, so the extrema determine
        # whether any finite sample can exceed the format range or reach its
        # reserved marker. Avoid converting a second full copy of the signal.
        if not channel.size:
            continue
        smallest, largest = np.min(channel), np.max(channel)
        if np.isnan(smallest):
            finite = channel[~np.isnan(channel)]
            if not finite.size:
                continue
            smallest, largest = np.min(finite), np.max(finite)
        if np.isinf(smallest) or np.isinf(largest):
            raise ValueError("physical values cannot contain infinity")
        converted_min = np.rint(np.float64(smallest) * gain + offset)
        converted_max = np.rint(np.float64(largest) * gain + offset)
        marker = _signal._digi_nan(fmt)
        lower, upper = _signal.SAMPLE_VALUE_RANGE[fmt]
        valid_lower = lower + 1 if marker == lower else lower
        if marker is not None and converted_min == marker:
            raise ValueError(
                f"physical channel {index} has values that collide with "
                f"format {fmt}'s missing marker {marker}"
            )
        if (
            not np.isfinite(converted_min)
            or not np.isfinite(converted_max)
            or converted_min < valid_lower
            or converted_max > upper
        ):
            raise ValueError(
                f"physical channel {index} exceeds format {fmt}'s "
                f"valid range {valid_lower} to {upper} after calibration"
            )


def _copy_signal_arrays(signals, dtype=None):
    """Copy uniform or per-channel arrays, optionally changing float width."""

    def copy_array(values):
        return values.copy() if dtype is None else values.astype(dtype, copy=True)

    if isinstance(signals, ExpandedSignals):
        return [copy_array(values) for values in signals.values]
    return copy_array(signals.values)


def _variable_digital_to_physical(read: RecordData, resolution: int):
    """Convert a combined variable-layout read using its layout calibration."""
    channels = read._model.selected_header.signals
    if any(signal.adc_gain is None or signal.baseline is None for signal in channels):
        raise ValueError("Cannot convert variable-layout values without calibration")
    dtype = f"float{resolution}"
    if isinstance(read.signals, ExpandedSignals):
        return tuple(
            np.where(
                np.ma.getmaskarray(values),
                np.nan,
                (np.ma.getdata(values) - signal.baseline) / signal.adc_gain,
            ).astype(dtype)
            for values, signal in zip(read.signals.values, channels)
        )
    values = read.signals.values
    result = np.empty(values.shape, dtype=dtype)
    for channel, signal in enumerate(channels):
        column = values[:, channel]
        result[:, channel] = np.where(
            np.ma.getmaskarray(column),
            np.nan,
            (np.ma.getdata(column) - signal.baseline) / signal.adc_gain,
        )
    return result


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


def _record_with_digital_missing_markers(
    read: RecordData, record=None, *, allow_markerless=False
):
    """Fill a masked digital view with its current format's missing markers."""
    from wfdb.io._signal import _digi_nan

    record = read._record if record is None else record
    expanded = isinstance(read.signals, ExpandedSignals)
    arrays = read.signals.values if expanded else (read.signals.values,)
    record = copy.copy(record)

    def marker(array, fmt):
        if fmt is None:
            return np.iinfo(array.dtype).min
        value = _digi_nan(fmt)
        if value is None:
            if allow_markerless:
                return 0
            raise ValueError(
                f"format {fmt} has no missing-sample marker; "
                "a legacy Record cannot represent masked digital samples"
            )
        return value

    if expanded:
        record.e_d_signal = [
            np.asarray(array)
            if array.mask is np.ma.nomask or not np.any(array.mask)
            else array.filled(marker(array, record.fmt[channel]))
            for channel, array in enumerate(arrays)
        ]
    else:
        values = np.asarray(read.signals.values)
        mask = read.signals.values.mask
        if mask is not np.ma.nomask and np.any(mask):
            values = values.copy()
            for channel, fmt in enumerate(record.fmt):
                values[mask[:, channel], channel] = marker(values, fmt)
        record.d_signal = values
    return record


def _restore_unmasked_marker_values(read: RecordData, converted, expanded, record):
    """Keep an unmasked marker-valued integer as a physical value."""
    from wfdb.io._signal import _digi_nan

    arrays = read.signals.values if expanded else read.signals.values.T
    output = converted if expanded else converted.T
    for channel, (values, physical) in enumerate(zip(arrays, output)):
        marker = _digi_nan(record.fmt[channel])
        if marker is None:
            continue
        positions = np.asarray(values) == marker
        if values.mask is not np.ma.nomask:
            positions &= ~np.ma.getmaskarray(values)
        if np.any(positions):
            physical[positions] = (marker - record.baseline[channel]) / record.adc_gain[
                channel
            ]


def _converted_read(
    read: RecordData, values, kind: SignalKind, mask=None
) -> RecordData:
    """Build a converted view without changing the original record or arrays."""
    if read._model is not None:
        from wfdb.io._read_model import _metadata_for_view

        model = read._model
        expanded = isinstance(read.signals, ExpandedSignals)
        if expanded:
            arrays = tuple(values)
            if kind == "digital":
                arrays = tuple(np.ma.getdata(array) for array in arrays)
        else:
            arrays = np.ma.getdata(values) if kind == "digital" else values
        metadata = _metadata_for_view(
            model.selected_header.record_fields,
            model.selected_header.signals,
            model.selected_header.comments,
            kind,
            "expanded" if expanded else "uniform",
        )
        converted = _from_read_model(
            replace(model, values=arrays, kind=kind, mask=mask, metadata=metadata)
        )
        object.__setattr__(
            converted, "_edited_values", getattr(read, "_edited_values", False)
        )
        return converted
    from wfdb.io.record import _LoadedSignalValues

    record = copy.copy(read._record)
    for name, value in vars(record).items():
        if isinstance(value, list):
            setattr(record, name, value.copy())
    expanded = isinstance(read.signals, ExpandedSignals)
    _LoadedSignalValues(values, kind == "physical", expanded).set_on_record(record)
    converted = _from_record(
        record, kind, expanded, mask=mask, write_formats=read._write_formats
    )
    object.__setattr__(
        converted, "_edited_values", getattr(read, "_edited_values", False)
    )
    return converted


def _from_record(
    record, kind: SignalKind, expanded: bool, mask=None, write_formats=None
) -> RecordData:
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
    return RecordData._create(
        signals,
        metadata,
        tuple(record.source_segments or ()),
        record,
        tuple(write_formats),
    )


def _from_read_model(model) -> RecordData:
    """Expose a directly decoded private model as one signal view."""
    values = model.values
    if model.kind == "digital":
        if model.expanded:
            masks = model.mask or (np.ma.nomask,) * len(values)
            values = tuple(
                np.ma.array(array, mask=mask, copy=False)
                for array, mask in zip(values, masks)
            )
        else:
            values = np.ma.array(
                values,
                mask=np.ma.nomask if model.mask is None else model.mask,
                copy=False,
            )
    if model.expanded:
        signals = ExpandedSignals(
            tuple(values),
            model.kind,
            model.metadata.n_frames,
            tuple(
                channel.samps_per_frame or 1
                for channel in model.selected_header.signals
            ),
        )
    else:
        signals = UniformSignals(values, model.kind)
    return RecordData._create(
        signals,
        model.metadata,
        model.source_segments,
        None,
        model.write_formats
        or tuple(channel.fmt for channel in model.selected_header.signals),
        model=model,
    )
