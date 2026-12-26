"""Private selected reads without a mutable Record during decoding."""

from __future__ import annotations

import datetime
from dataclasses import dataclass, replace

import numpy as np

from wfdb.io import _header, _signal
from wfdb.io.metadata import (
    ChannelMetadata,
    LogicalSignalMetadata,
    RecordMetadata,
    SignalStorageMetadata,
    _plain_int,
)


@dataclass(frozen=True)
class _ReadModel:
    """Hold a selected view and its immutable source fields."""

    selected_header: _header._ParsedSingleSegmentHeader
    source_header: (
        _header._ParsedSingleSegmentHeader | _header._ParsedMultiSegmentHeader
    )
    source_signal_header: _header._ParsedSingleSegmentHeader | None
    source_segments: tuple
    source_start: int
    source_stop: int
    source_channels: tuple[int, ...]
    values: np.ndarray | tuple[np.ndarray, ...]
    kind: str
    expanded: bool
    raw_alignment: bool
    incomplete_skew_tail: bool
    mask: np.ndarray | tuple[np.ndarray, ...] | None
    metadata: object
    write_formats: tuple[str | None, ...] | None = None
    source_layout: str | None = None
    unset_signal_fields: tuple[str, ...] = ()
    segment_headers: tuple[tuple[str, _header._ParsedSingleSegmentHeader], ...] = ()
    loaded_source_channels: tuple[int, ...] | None = None

    def to_record(self, current_values):
        """Project current values to a legacy Record only when requested."""
        from wfdb.io.record import _ReadSource, _record_from_header_fields

        record = _record_from_header_fields(self.selected_header)
        for name in self.unset_signal_fields:
            setattr(record, name, None)
        if self.source_segments:
            record.layout = self.source_layout
            record.sig_segments = None
            # Flattened records have no declaration for these source-file
            # fields. A list of None values is different to the legacy None
            # field when preparing a write.
            for name in (
                "file_name",
                "skew",
                "byte_offset",
                "adc_res",
                "adc_zero",
                "init_value",
                "checksum",
                "block_size",
            ):
                values = getattr(record, name)
                if values is not None and all(value is None for value in values):
                    setattr(record, name, None)
        field = ("e_" if self.expanded else "") + (
            "p_signal" if self.kind == "physical" else "d_signal"
        )
        if self.kind == "digital":
            # Share the decoded integers as the reader's Record did. Callers that
            # need legacy markers fill them from the current mask themselves.
            if self.expanded:
                values = [np.ma.getdata(array) for array in current_values]
            else:
                values = np.ma.getdata(current_values)
        else:
            values = list(current_values) if self.expanded else current_values
        setattr(record, field, values)
        record.source_segments = (
            list(self.source_segments) if self.source_segments else None
        )
        record._read_source = _ReadSource(
            self.source_header,
            self.source_start,
            self.source_stop,
            self.source_channels,
            self.source_signal_header,
        )
        skew = record.skew
        if skew is not None and any(skew):
            if self.raw_alignment:
                record._read_skew = tuple(skew)
                record._incomplete_skew_tail = self.incomplete_skew_tail
            else:
                record._applied_skew = list(skew)
        return record


def _adjust_time(base_date, base_time, fs, start):
    """Return the selected view's date and time."""
    if not start or base_time is None:
        return base_date, base_time
    delta = datetime.timedelta(seconds=start / fs)
    if base_date is not None:
        result = datetime.datetime.combine(base_date, base_time) + delta
        return result.date(), result.time()
    result = datetime.datetime.combine(datetime.date.today(), base_time) + delta
    return base_date, result.time()


def _check_read_inputs(length, n_sig, start, stop, channels, physical, resolution):
    """Validate read coordinates and channels for both reader paths."""
    if not hasattr(start, "__index__"):
        raise TypeError("sampfrom must be an integer")
    if not hasattr(stop, "__index__"):
        raise TypeError("sampto must be an integer")
    if not isinstance(channels, list):
        raise TypeError("channels must be a list of integers")
    if start < 0:
        raise ValueError("sampfrom must be a non-negative integer")
    if start > length:
        raise ValueError("sampfrom must be shorter than the signal length")
    if stop < 0:
        raise ValueError("sampto must be a non-negative integer")
    if stop > length:
        raise ValueError("sampto must be shorter than the signal length")
    if stop <= start:
        raise ValueError("sampto must be greater than sampfrom")
    if channels and min(channels) < 0:
        raise ValueError("Input channels must all be non-negative integers")
    if channels and max(channels) >= n_sig:
        raise ValueError(
            "Input channels must all be lower than the total number of channels"
        )
    if len(set(channels)) != len(channels):
        raise ValueError("channels must not contain duplicates")
    if resolution not in (64, 32, 16, 8):
        raise ValueError("return_res must be one of the following: 64, 32, 16, 8")
    if physical and resolution == 8:
        raise ValueError(
            "return_res must be one of the following when physical is True: 64, 32, 16"
        )


def _smooth_frame_values(values, samples_per_frame, formats, kind):
    """Smooth expanded frame arrays with the existing WFDB rounding rule."""
    spf = [count or 1 for count in samples_per_frame]
    if kind == "physical":
        intermediate_dtype = np.dtype("float64")
        allowed_dtypes = (np.dtype("float32"), np.dtype("float64"))
    elif kind == "digital":
        intermediate_dtype = np.dtype("int64")
        allowed_dtypes = tuple(np.dtype(f"int{bits}") for bits in (8, 16, 32, 64))
    else:
        raise ValueError("sigtype must be 'physical' or 'digital'")
    n_sig = len(values)
    n_frames = len(values[0]) // spf[0]
    input_dtypes = set()
    for channel in range(n_sig):
        if len(values[channel]) != n_frames * spf[channel]:
            raise ValueError(
                "length mismatch: signal %d has %d samples, expected %dx%d"
                % (channel, len(values), n_frames, spf[channel])
            )
        input_dtypes.add(values[channel].dtype)
    for output_dtype in allowed_dtypes:
        if all(dtype <= output_dtype for dtype in input_dtypes):
            break
    result = np.empty((n_frames, n_sig), dtype=output_dtype)
    for channel in range(n_sig):
        count = spf[channel]
        if count == 1:
            result[:, channel] = values[channel]
            continue
        invalid = (
            _signal._digi_nan(formats[channel])
            if kind == "digital" and formats and formats[channel]
            else None
        )
        frames = values[channel].reshape(-1, count)
        for start in range(0, n_frames, 65536):
            stop = start + 65536
            chunk = frames[start:stop, :]
            total = np.sum(chunk, axis=1, dtype=intermediate_dtype)
            if kind == "digital":
                quotient, remainder = np.divmod(total, count)
                quotient += remainder >= (count + 1) // 2
                result[start:stop, channel] = quotient
            else:
                result[start:stop, channel] = total / count
            if invalid is not None:
                missing = np.any(chunk == invalid, axis=1)
                result[start:stop, channel][missing] = invalid
    return result


def _dac_values(values, formats, gains, baselines, expanded, resolution):
    """Convert digital arrays to physical values from explicit calibration."""
    dtype = (
        "float64" if resolution == 64 else "float32" if resolution == 32 else "float16"
    )
    if expanded:
        converted = []
        for array, fmt, gain, baseline in zip(values, formats, gains, baselines):
            # A channel absent from every segment in the window has no format
            if fmt in (None, "0"):
                converted.append(np.full(array.shape, np.nan, dtype=dtype))
                continue
            missing = array == _signal._digi_nan(fmt)
            physical = array.astype(dtype, copy=False)
            np.subtract(physical, baseline, physical)
            np.divide(physical, gain, physical)
            physical[missing] = np.nan
            converted.append(physical)
        return converted
    if "0" in formats or None in formats:
        missing = np.zeros(values.shape, dtype=bool)
        for index, fmt in enumerate(formats):
            missing[:, index] = (
                True
                if fmt in (None, "0")
                else values[:, index] == _signal._digi_nan(fmt)
            )
        # Such a channel has no calibration either
        gains = [1 if gain is None else gain for gain in gains]
        baselines = [0 if base is None else base for base in baselines]
    else:
        missing = values == _signal._digi_nan(formats)
    converted = values.astype(dtype, copy=False)
    np.subtract(converted, baselines, converted)
    np.divide(converted, gains, converted)
    converted[missing] = np.nan
    return converted


def _digital_mask(values, channels, expanded):
    """Find missing samples without making a mask for gap-free reads."""
    if expanded:
        masks = None
        for index, (array, signal) in enumerate(zip(values, channels)):
            missing = (
                np.ones(array.shape, dtype=bool)
                if signal.fmt == "0"
                else array == _signal._digi_nan(signal.fmt)
            )
            if np.any(missing):
                if masks is None:
                    masks = [np.ma.nomask] * len(values)
                masks[index] = missing
        return None if masks is None else tuple(masks)
    if any(signal.fmt == "0" for signal in channels):
        masks = np.zeros(values.shape, dtype=bool)
        for index, signal in enumerate(channels):
            masks[:, index] = (
                True
                if signal.fmt == "0"
                else values[:, index] == _signal._digi_nan(signal.fmt)
            )
    else:
        markers = [_signal._digi_nan(signal.fmt) for signal in channels]
        masks = values == (markers[0] if len(set(markers)) == 1 else markers)
    return masks if np.any(masks) else None


def _metadata_for_view(fields, signals, comments, kind, layout):
    """Build the existing public metadata classes from selected fields."""
    channel_metadata = tuple(
        ChannelMetadata(
            logical=LogicalSignalMetadata(
                name=signal.sig_name,
                units=signal.units,
                adc_gain=(
                    None if getattr(signal, "uncalibrated", False) else signal.adc_gain
                ),
                baseline=signal.baseline,
            ),
            storage=SignalStorageMetadata(
                file_name=signal.file_name,
                format=signal.fmt,
                samples_per_frame=_plain_int(signal.samps_per_frame),
                byte_offset=_plain_int(signal.byte_offset),
                # An ADC resolution that is not given, or 0, is unknown
                adc_res=_plain_int(signal.adc_res) or None,
                adc_zero=_plain_int(signal.adc_zero),
                init_value=_plain_int(signal.init_value),
                checksum=_plain_int(signal.checksum),
                block_size=_plain_int(signal.block_size),
            ),
        )
        for signal in signals
    )
    return RecordMetadata(
        record_name=fields.record_name,
        n_signals=len(signals),
        n_frames=fields.sig_len,
        fs=fields.fs,
        base_time=fields.base_time,
        base_date=fields.base_date,
        comments=tuple(comments),
        signals=tuple(channel.logical for channel in channel_metadata),
        loaded_forms=(f"{kind}_{layout}",),
        channels=channel_metadata,
    )


def read_single_segment(
    parsed,
    *,
    dir_name,
    wfdb_archive,
    start,
    stop,
    channels,
    channel_names,
    missing_channels,
    kind,
    layout,
    signal_alignment,
    resolution,
):
    """Decode one parsed header directly into a selected private model."""
    from wfdb.io.record import _get_wanted_channels

    fields = parsed.record_fields
    signals = parsed.signals or ()
    if fields.sig_len is None and not signals:
        length = 0
    elif fields.sig_len is None:
        first_file = signals[0].file_name
        length = _signal._infer_sig_len(
            file_name=first_file,
            fmt=signals[0].fmt,
            tsamps_per_frame=sum(
                signal.samps_per_frame or 1
                for signal in signals
                if signal.file_name == first_file
            ),
            byte_offset=signals[0].byte_offset,
            dir_name=dir_name,
            pn_dir=None,
            wfdb_archive=wfdb_archive,
        )
    else:
        length = fields.sig_len
    if stop is None:
        stop = length
    if channel_names is not None:
        available = [signal.sig_name for signal in signals]
        if missing_channels == "error":
            missing = list(
                dict.fromkeys(name for name in channel_names if name not in available)
            )
            if missing:
                raise ValueError(
                    f"Unknown channel name(s): {missing!r}; "
                    f"available channel names: {available!r}"
                )
        channels = _get_wanted_channels(channel_names, available)
        if missing_channels == "ignore" and not channels:
            raise ValueError("None of the requested channel names are present")
    elif channels is None:
        channels = list(range(fields.n_sig))
    _check_read_inputs(
        length, fields.n_sig, start, stop, channels, kind == "physical", resolution
    )
    if fields.n_sig == 0:
        raise ValueError("No signal values were returned for the selected channels")
    selected = tuple(signals[channel] for channel in channels)
    arrays = _signal._rd_segment(
        file_name=[signal.file_name for signal in signals],
        dir_name=dir_name,
        pn_dir=None,
        fmt=[signal.fmt for signal in signals],
        n_sig=fields.n_sig,
        sig_len=length,
        byte_offset=[signal.byte_offset for signal in signals],
        samps_per_frame=[signal.samps_per_frame for signal in signals],
        skew=[signal.skew for signal in signals],
        init_value=[signal.init_value for signal in signals],
        sampfrom=start,
        sampto=stop,
        channels=channels,
        ignore_skew=signal_alignment == "raw",
        return_res=resolution,
        wfdb_archive=wfdb_archive,
    )
    expanded = layout == "expanded"
    if expanded:
        digital = tuple(arrays)
    else:
        digital = _smooth_frame_values(
            arrays,
            [signal.samps_per_frame for signal in selected],
            [signal.fmt for signal in selected],
            "digital",
        )
    if (stop - start) != length:
        if expanded:
            checksums = _signal._digital_checksums(digital, expanded=True)
            selected = tuple(
                replace(signal, checksum=checksum, init_value=int(array[0]))
                for signal, checksum, array in zip(selected, checksums, digital)
            )
        else:
            checksums = _signal._digital_checksums(digital, expanded=False)
            selected = tuple(
                replace(
                    signal,
                    checksum=checksum,
                    init_value=int(digital[0, index]),
                )
                for index, (signal, checksum) in enumerate(zip(selected, checksums))
            )
    # A format-8 file has no reserved integer marker for the samples beyond a
    # skewed channel's end. The decoder uses zero in those positions; the view
    # must identify them independently of their value.
    missing_tail = (
        _signal._format8_missing_skew_tails(
            [signal.file_name for signal in signals],
            [signal.fmt for signal in signals],
            [signal.samps_per_frame for signal in signals],
            [signal.byte_offset for signal in signals],
            [signal.skew for signal in signals],
            channels,
            start,
            stop,
            dir_name,
            wfdb_archive=wfdb_archive,
        )
        if signal_alignment == "aligned"
        else [0] * len(selected)
    )
    if kind == "physical":
        values = _dac_values(
            digital,
            [signal.fmt for signal in selected],
            [signal.adc_gain for signal in selected],
            [signal.baseline for signal in selected],
            expanded,
            resolution,
        )
        if expanded:
            values = tuple(values)
        for index, frames in enumerate(missing_tail):
            if frames:
                if expanded:
                    values[index][
                        -frames * (selected[index].samps_per_frame or 1) :
                    ] = np.nan
                else:
                    values[-frames:, index] = np.nan
        mask = None
    else:
        dtype = f"int{resolution}"
        arrays = digital if expanded else (digital,)
        converted = []
        for array in arrays:
            if array.dtype != dtype:
                if not np.can_cast(array.dtype, dtype, "safe"):
                    raise ValueError(
                        "Cannot convert digital samples to lower dtype. "
                        "Risk of overflow/underflow."
                    )
                array = array.astype(dtype, copy=False)
            converted.append(array)
        values = tuple(converted) if expanded else converted[0]
        mask = _digital_mask(values, selected, expanded)
        if any(missing_tail):
            if expanded:
                mask = [
                    np.zeros(len(array), dtype=bool)
                    if mask is None or mask[index] is np.ma.nomask
                    else mask[index].copy()
                    for index, array in enumerate(values)
                ]
                for index, frames in enumerate(missing_tail):
                    if frames:
                        mask[index][
                            -frames * (selected[index].samps_per_frame or 1) :
                        ] = True
                mask = tuple(mask)
            else:
                mask = (
                    np.zeros(values.shape, dtype=bool) if mask is None else mask.copy()
                )
                for index, frames in enumerate(missing_tail):
                    if frames:
                        mask[-frames:, index] = True
    base_date, base_time = _adjust_time(
        fields.base_date, fields.base_time, fields.fs, start
    )
    selected_fields = replace(
        fields,
        n_sig=len(selected),
        sig_len=stop - start,
        base_date=base_date,
        base_time=base_time,
    )
    selected_header = _header._ParsedSingleSegmentHeader(
        selected_fields, selected, parsed.comments
    )
    metadata = _metadata_for_view(
        selected_fields, selected, parsed.comments, kind, layout
    )
    return _ReadModel(
        selected_header=selected_header,
        source_header=parsed,
        source_signal_header=None,
        source_segments=(),
        source_start=start,
        source_stop=stop,
        source_channels=tuple(channels),
        values=values,
        kind=kind,
        expanded=expanded,
        raw_alignment=signal_alignment == "raw",
        incomplete_skew_tail=signal_alignment == "raw"
        and stop < length
        and any(signal.skew not in (None, 0) for signal in selected),
        mask=mask,
        metadata=metadata,
    )
