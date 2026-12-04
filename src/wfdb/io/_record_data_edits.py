"""Validated edits of selected record data and its private read model."""

import copy
import datetime
import operator
import re
from dataclasses import replace

import numpy as np

from wfdb.io import _header
from wfdb.io._read_model import _adjust_time, _metadata_for_view
from wfdb.io.signal_values import ExpandedSignals, _from_read_model


def _clean_signals(signals):
    """Clear sample-dependent declarations after changing a selected view."""
    return tuple(replace(signal, init_value=None, checksum=None) for signal in signals)


def _selection_signals(read, arrays, indices, expanded):
    """Derive sample declarations from the selected current values."""
    from wfdb.io import _signal

    if read.source_segments and read.signals.kind == "physical":
        # The flattened physical reader has no one digital declaration for
        # the assembled samples; preserve that contract after selection.
        return _clean_signals(
            read._model.selected_header.signals[index] for index in indices
        )
    selected = []
    for output_index, source_index in enumerate(indices):
        signal = read._model.selected_header.signals[source_index]
        values = arrays[output_index] if expanded else arrays[:, output_index]
        digital = None
        if read.signals.kind == "digital":
            missing = np.ma.getmaskarray(values)
            marker = _signal._digi_nan(signal.fmt) if signal.fmt else None
            if not np.any(missing):
                digital = np.ma.getdata(values)
            elif marker is not None:
                digital = np.ma.getdata(values).copy()
                digital[missing] = marker
        elif all(
            value is not None
            for value in (signal.fmt, signal.adc_gain, signal.baseline)
        ):
            try:
                digital = _signal._adc_values(
                    [values],
                    [signal.fmt],
                    [signal.adc_gain],
                    [signal.baseline],
                    expanded=True,
                )[0]
            except (TypeError, ValueError):
                pass
        selected.append(
            replace(
                signal,
                init_value=int(digital[0])
                if digital is not None and len(digital)
                else None,
                checksum=int(np.sum(digital) % 65536) if digital is not None else None,
            )
        )
    return tuple(selected)


def _validate_digital_ranges(read, arrays):
    """Reject replacement samples outside known source channel formats."""
    from wfdb.io import _signal

    formats = read._write_formats
    for index, values in enumerate(arrays):
        fmt = formats[index] if formats is not None else None
        if fmt not in _signal.SAMPLE_VALUE_RANGE:
            continue
        marker = _signal._digi_nan(fmt)
        lower, upper = _signal.SAMPLE_VALUE_RANGE[fmt]
        valid_lower = lower + 1 if marker == lower else lower
        data = np.ma.getdata(values)
        missing = np.ma.getmaskarray(values)
        valid = data[~missing]
        if not valid.size:
            continue
        if marker is not None and np.any(valid == marker):
            raise ValueError(
                f"digital channel {index} has an unmasked value equal to "
                f"format {fmt}'s missing marker {marker}"
            )
        if np.min(valid) < valid_lower or np.max(valid) > upper:
            raise ValueError(
                f"digital channel {index} exceeds format {fmt}'s "
                f"valid range {valid_lower} to {upper}"
            )


def _edited_result(result):
    """Mark a new result whose sample-dependent header fields must be derived."""
    object.__setattr__(result, "_edited_values", True)
    return result


def _selected_model(read, values, mask, selected, start, stop, channels):
    """Build a coherent model after a frame or channel selection."""
    model = read._model
    fields = model.selected_header.record_fields
    base_date, base_time = _adjust_time(
        fields.base_date, fields.base_time, fields.fs, start
    )
    updated_fields = replace(
        fields,
        n_sig=len(channels),
        sig_len=stop - start,
        base_date=base_date,
        base_time=base_time,
    )
    selected_header = _header._ParsedSingleSegmentHeader(
        updated_fields, selected, model.selected_header.comments
    )
    layout = "expanded" if model.expanded else "uniform"
    metadata = _metadata_for_view(
        updated_fields, selected, model.selected_header.comments, model.kind, layout
    )
    segments = tuple(
        type(segment)(
            segment.name,
            max(segment.start, start) - start,
            min(segment.stop, stop) - start,
        )
        for segment in model.source_segments
        if segment.start < stop and segment.stop > start
    )
    signal_header = model.source_signal_header
    if model.source_layout == "fixed":
        first_name = next(
            (segment.name for segment in segments if segment.name != "~"), None
        )
        if first_name is not None:
            signal_header = dict(getattr(model, "segment_headers", ())).get(
                first_name, signal_header
            )
    skewed = any(signal.skew not in (None, 0) for signal in selected)
    return replace(
        model,
        selected_header=selected_header,
        source_signal_header=signal_header,
        source_segments=segments,
        source_start=model.source_start + start,
        source_stop=model.source_start + stop,
        source_channels=tuple(model.source_channels[index] for index in channels),
        values=values,
        mask=mask,
        metadata=metadata,
        write_formats=tuple(model.write_formats[index] for index in channels)
        if model.write_formats is not None
        else None,
        incomplete_skew_tail=model.raw_alignment
        and skewed
        and (model.incomplete_skew_tail or stop < read.metadata.n_frames),
    )


def select_record_data(read, start, stop, channels, channel_names):
    """Select copied current samples and update source-relative provenance."""
    model = read._model
    frames = read.metadata.n_frames
    if isinstance(start, bool) or isinstance(stop, bool):
        raise TypeError("start and stop must be integers")
    try:
        start = operator.index(start)
        stop = frames if stop is None else operator.index(stop)
    except TypeError as error:
        raise TypeError("start and stop must be integers") from error
    if start < 0 or stop > frames or stop <= start:
        raise ValueError("Require 0 <= start < stop <= current frame count")
    if channels is not None and channel_names is not None:
        raise ValueError("Pass either channels or channel_names, not both")
    if channel_names is not None:
        if not isinstance(channel_names, (list, tuple)) or not channel_names:
            raise ValueError("channel_names must be a nonempty sequence")
        available = [signal.name for signal in read.metadata.signals]
        if any(available.count(name) != 1 for name in channel_names):
            raise ValueError("channel_names must uniquely identify loaded channels")
        channels = [available.index(name) for name in channel_names]
    elif channels is None:
        channels = list(range(read.metadata.n_signals))
    if not isinstance(channels, (list, tuple)) or not channels:
        raise ValueError("channels must be a nonempty sequence")
    try:
        indices = [operator.index(index) for index in channels]
    except TypeError as error:
        raise TypeError("channel indices must be integers") from error
    if (
        any(isinstance(index, bool) for index in channels)
        or len(set(indices)) != len(indices)
        or any(index < 0 or index >= read.metadata.n_signals for index in indices)
    ):
        raise ValueError("channels must be distinct indices in the loaded view")
    expanded = isinstance(read.signals, ExpandedSignals)
    if expanded:
        factors = read.signals.samples_per_frame
        arrays = tuple(
            read.signals.values[index][start * factors[index] : stop * factors[index]]
            for index in indices
        )
    else:
        arrays = read.signals.values[start:stop, :][:, indices]
    if read.signals.kind == "digital":
        arrays, mask = _copy_digital(arrays, expanded)
    else:
        arrays = tuple(array.copy() for array in arrays) if expanded else arrays.copy()
        mask = None
    if model is None:
        return _legacy_edited_read(read, arrays, mask, start, stop, indices)
    selected = _selection_signals(read, arrays, indices, expanded)
    return _edited_result(
        _from_read_model(
            _selected_model(read, arrays, mask, selected, start, stop, indices)
        )
    )


def _copy_digital(values, expanded):
    """Copy digital data and masks, keeping the no-mask fast path."""
    arrays = values if expanded else (values,)
    copied = tuple(np.ma.array(array, copy=True) for array in arrays)
    masks = tuple(array.mask for array in copied)
    mask = None if all(value is np.ma.nomask for value in masks) else masks
    if not expanded:
        return np.ma.getdata(copied[0]), None if mask is None else masks[0]
    return tuple(np.ma.getdata(array) for array in copied), mask


def replace_record_values(read, values, missing):
    """Validate replacement arrays and keep the source selection unchanged."""
    model = read._model
    expanded = isinstance(read.signals, ExpandedSignals)
    if expanded:
        if (
            not isinstance(values, (list, tuple))
            or len(values) != read.metadata.n_signals
        ):
            raise ValueError("expanded values need one array per loaded channel")
        arrays = tuple(values)
    else:
        arrays = (values,)
    expected_kind = "f" if read.signals.kind == "physical" else "iu"
    for index, array in enumerate(arrays):
        if not isinstance(array, np.ndarray):
            raise ValueError("replacement values must be NumPy arrays")
        if array.dtype.kind not in expected_kind:
            raise ValueError(
                f"{read.signals.kind} replacement values have the wrong dtype"
            )
        if array.ndim != (1 if expanded else 2):
            raise ValueError("replacement values must keep the loaded layout")
        expected_shape = (
            (read.metadata.n_frames * read.signals.samples_per_frame[index],)
            if expanded
            else (read.metadata.n_frames, read.metadata.n_signals)
        )
        if array.shape != expected_shape:
            raise ValueError(
                f"replacement channel {index} has shape {array.shape}; "
                f"expected {expected_shape}"
            )
    if read.signals.kind == "physical":
        if missing is not None or any(isinstance(a, np.ma.MaskedArray) for a in arrays):
            raise ValueError("physical values use NaN, not a separate missing mask")
        if any(np.isinf(array).any() for array in arrays):
            raise ValueError("physical values cannot contain infinity")
        copied = tuple(array.copy() for array in arrays)
        mask = None
    else:
        masked = [isinstance(array, np.ma.MaskedArray) for array in arrays]
        if all(masked):
            if missing is not None:
                raise ValueError("masked digital arrays already carry missing samples")
        elif not any(masked) and missing == "none":
            pass
        else:
            raise ValueError(
                'plain digital arrays require missing="none"; '
                "use NumPy masked arrays for missing samples"
            )
        _validate_digital_ranges(read, arrays)
        copied, mask = _copy_digital(arrays if expanded else arrays[0], expanded)
    result_values = copied if expanded or read.signals.kind == "digital" else copied[0]
    if model is None:
        return _legacy_edited_read(
            read,
            result_values,
            mask,
            0,
            read.metadata.n_frames,
            list(range(read.metadata.n_signals)),
        )
    selected = _clean_signals(model.selected_header.signals)
    edited = _selected_model(
        read,
        result_values,
        mask,
        selected,
        0,
        read.metadata.n_frames,
        list(range(read.metadata.n_signals)),
    )
    return _edited_result(_from_read_model(edited))


def _text_sequence(values, field, count=None):
    """Validate an entire sequence of header text values."""
    if not isinstance(values, (list, tuple)):
        raise TypeError(f"{field} must be a sequence of strings")
    if count is not None and len(values) != count:
        raise ValueError(f"{field} must contain one value per loaded channel")
    if any(not isinstance(value, str) for value in values):
        raise TypeError(f"{field} must contain strings")
    return tuple(values)


def _require_printable_ascii(values):
    """Reject header text that the current reader would silently change."""
    if any(not value.isascii() or not value.isprintable() for value in values):
        raise ValueError("WFDB header text must be printable ASCII")


def replace_record_channel_metadata(read, names, units):
    """Correct selected channel labels without changing sample calibration."""
    if names is None and units is None:
        raise ValueError("Pass names or units to with_channels")
    count = read.metadata.n_signals
    if names is not None:
        names = _text_sequence(names, "names", count)
        if any(
            not name or name != name.strip() or re.search(r"[\x00-\x1f\x7f-\x9f]", name)
            for name in names
        ):
            raise ValueError(
                "channel names must be nonempty, with no surrounding "
                "whitespace or control characters"
            )
        if len(set(names)) != len(names):
            raise ValueError("channel names must be unique")
        _require_printable_ascii(names)
    if units is not None:
        units = _text_sequence(units, "units", count)
        if any(not unit or re.search(r"\s", unit) for unit in units):
            raise ValueError("units must be nonempty and contain no whitespace")
        _require_printable_ascii(units)
    return _replace_record_metadata(read, names=names, units=units)


def replace_record_comments(read, comments):
    """Replace selected-view comments after validating header line safety."""
    comments = _text_sequence(comments, "comments")
    if any(re.search(r"[\t\n\r\f\v]", comment) for comment in comments):
        raise ValueError("comments may not contain tabs or line breaks")
    if any(comment != comment.strip(" #") for comment in comments):
        raise ValueError("comments must not start or end with spaces or '#'")
    _require_printable_ascii(comments)
    return _replace_record_metadata(read, comments=comments)


def _calibration_fields(values, field, count):
    """Require one calibration value for each loaded channel."""
    if not isinstance(values, (list, tuple)) or len(values) != count:
        raise ValueError(f"{field} must contain one value per loaded channel")
    return tuple(values)


def replace_record_calibration(read, adc_gain, baseline, mode):
    """Change digital calibration while preserving one chosen signal meaning."""
    if read.signals.kind != "digital":
        raise ValueError(
            "with_calibration applies only to digital values; choose calibration "
            "with write options for physical values"
        )
    if mode not in ("rescale", "reinterpret"):
        raise ValueError("mode must be 'rescale' or 'reinterpret'")
    count = read.metadata.n_signals
    adc_gain = _calibration_fields(adc_gain, "adc_gain", count)
    baseline = _calibration_fields(baseline, "baseline", count)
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
    calibration = (tuple(gains), tuple(offsets))
    if mode == "reinterpret":
        return _replace_record_metadata(read, calibration=calibration)

    old = read.metadata.signals
    missing = [
        index
        for index, signal in enumerate(old)
        if signal.adc_gain is None
        or signal.baseline is None
        or not np.isfinite(signal.adc_gain)
        or signal.adc_gain <= 0
    ]
    if missing:
        raise ValueError(
            "Cannot rescale channels without current adc_gain and baseline: "
            + ", ".join(map(str, missing))
        )
    expanded = isinstance(read.signals, ExpandedSignals)
    channels = read.signals.values if expanded else tuple(read.signals.values.T)
    output = []
    for index, channel in enumerate(channels):
        mask = np.ma.getmaskarray(channel)
        source = np.ma.getdata(channel)
        converted = np.zeros(source.shape, dtype=np.int64)
        valid = ~mask
        if np.any(valid):
            physical = (source[valid].astype(np.float64) - old[index].baseline) / old[
                index
            ].adc_gain
            rounded = np.rint(physical * gains[index] + offsets[index])
            limits = np.iinfo(np.int64)
            if (
                not np.all(np.isfinite(rounded))
                or np.any(rounded < limits.min)
                or np.any(rounded >= -float(limits.min))
            ):
                raise ValueError(f"rescaled channel {index} exceeds integer range")
            converted[valid] = rounded.astype(np.int64)
        output.append(np.ma.array(converted, mask=mask, copy=False))
    _validate_digital_ranges(read, output)
    casted = []
    for index, (source, converted) in enumerate(zip(channels, output, strict=True)):
        bounds = np.iinfo(source.dtype)
        valid = np.ma.getdata(converted)[~np.ma.getmaskarray(converted)]
        if valid.size and (np.min(valid) < bounds.min or np.max(valid) > bounds.max):
            raise ValueError(
                f"rescaled channel {index} exceeds loaded {source.dtype} "
                "resolution; reread with a higher resolution"
            )
        casted.append(
            np.ma.array(
                np.ma.getdata(converted).astype(source.dtype),
                mask=np.ma.getmaskarray(converted),
                copy=False,
            )
        )
    arrays = tuple(casted) if expanded else np.ma.column_stack(casted)
    return _replace_record_metadata(
        read, calibration=calibration, replacement_values=arrays
    )


def shift_record_time(read, delta):
    """Shift the selected start date or time without changing its source."""
    if not isinstance(delta, datetime.timedelta):
        raise TypeError("delta must be a datetime.timedelta")
    base_date = read.metadata.base_date
    base_time = read.metadata.base_time
    if base_date is None and base_time is None:
        raise ValueError("Cannot shift a record without a base date or time")
    if base_date is not None and base_time is None:
        if delta.seconds or delta.microseconds:
            raise ValueError("A date-only record can shift by whole days only")
        try:
            shifted_date = base_date + delta
        except OverflowError as error:
            raise ValueError("Shifted date is outside years 1 to 9999") from error
        # A WFDB header cannot write a date without a time. Normalize the
        # date-only input to midnight so the edited result can be saved.
        return _replace_record_metadata(read, timing=(shifted_date, datetime.time(0)))
    if base_time.tzinfo is not None:
        raise ValueError("WFDB base times cannot have time zones")
    if base_date is None:
        day_us = 24 * 60 * 60 * 1_000_000
        clock_us = (
            base_time.hour * 3600 + base_time.minute * 60 + base_time.second
        ) * 1_000_000 + base_time.microsecond
        delta_us = (
            delta.days * 24 * 60 * 60 + delta.seconds
        ) * 1_000_000 + delta.microseconds
        clock_us = (clock_us + delta_us) % day_us
        hour, clock_us = divmod(clock_us, 3600 * 1_000_000)
        minute, clock_us = divmod(clock_us, 60 * 1_000_000)
        second, microsecond = divmod(clock_us, 1_000_000)
        shifted_time = datetime.time(hour, minute, second, microsecond)
        return _replace_record_metadata(read, timing=(None, shifted_time))
    try:
        shifted = datetime.datetime.combine(base_date, base_time) + delta
    except OverflowError as error:
        raise ValueError("Shifted date is outside years 1 to 9999") from error
    return _replace_record_metadata(read, timing=(shifted.date(), shifted.time()))


def _replace_record_metadata(
    read,
    *,
    names=None,
    units=None,
    comments=None,
    timing=None,
    calibration=None,
    replacement_values=None,
):
    """Copy arrays and change only the selected view's header metadata."""
    model = read._model
    expanded = isinstance(read.signals, ExpandedSignals)
    current = read.signals.values if replacement_values is None else replacement_values
    if read.signals.kind == "digital":
        values, mask = _copy_digital(current, expanded)
    else:
        values = (
            tuple(value.copy() for value in current) if expanded else current.copy()
        )
        mask = None
    if model is None:
        from wfdb.io.signal_values import _from_record

        record = copy.copy(read._record)
        for field, value in vars(record).items():
            if isinstance(value, list):
                setattr(record, field, value.copy())
        if names is not None:
            record.sig_name = list(names)
        if units is not None:
            record.units = list(units)
        if comments is not None:
            record.comments = list(comments)
        if timing is not None:
            record.base_date, record.base_time = timing
        if calibration is not None:
            record.adc_gain = list(calibration[0])
            record.baseline = list(calibration[1])
        if replacement_values is not None:
            record.init_value = [None] * read.metadata.n_signals
            record.checksum = [None] * read.metadata.n_signals
        field = ("e_" if expanded else "") + (
            "p_signal" if read.signals.kind == "physical" else "d_signal"
        )
        setattr(record, field, list(values) if expanded else values)
        result = _from_record(
            record,
            read.signals.kind,
            expanded,
            mask=mask,
            write_formats=read._write_formats,
        )
    else:
        selected = tuple(
            replace(
                signal,
                sig_name=signal.sig_name if names is None else names[index],
                units=signal.units if units is None else units[index],
                adc_gain=signal.adc_gain
                if calibration is None
                else calibration[0][index],
                baseline=signal.baseline
                if calibration is None
                else calibration[1][index],
            )
            for index, signal in enumerate(model.selected_header.signals)
        )
        if replacement_values is not None:
            selected = _clean_signals(selected)
        selected_comments = (
            model.selected_header.comments if comments is None else comments
        )
        fields = model.selected_header.record_fields
        if timing is not None:
            fields = replace(fields, base_date=timing[0], base_time=timing[1])
        header = replace(
            model.selected_header,
            record_fields=fields,
            signals=selected,
            comments=selected_comments,
        )
        metadata = _metadata_for_view(
            header.record_fields,
            selected,
            selected_comments,
            model.kind,
            "expanded" if expanded else "uniform",
        )
        result = _from_read_model(
            replace(
                model,
                selected_header=header,
                values=values,
                mask=mask,
                metadata=metadata,
            )
        )
    object.__setattr__(
        result,
        "_edited_values",
        replacement_values is not None or getattr(read, "_edited_values", False),
    )
    return result


def _legacy_edited_read(read, values, mask, start, stop, channels):
    """Keep old saved reads editable without inventing lost provenance."""
    from wfdb.io.record import _ReadSource
    from wfdb.io.signal_values import _from_record

    source = copy.copy(read._record)
    old_count = read.metadata.n_signals
    for field in _header.SIGNAL_SPECS.index:
        items = getattr(source, field, None)
        if isinstance(items, (list, tuple)) and len(items) == old_count:
            setattr(source, field, [items[index] for index in channels])
    for field in ("_applied_skew", "_read_skew"):
        items = getattr(source, field, None)
        if isinstance(items, (list, tuple)) and len(items) == old_count:
            setattr(source, field, [items[index] for index in channels])
    source.n_sig = len(channels)
    source.sig_len = stop - start
    source.base_date, source.base_time = _adjust_time(
        source.base_date, source.base_time, source.fs, start
    )
    source.source_segments = [
        type(segment)(
            segment.name,
            max(segment.start, start) - start,
            min(segment.stop, stop) - start,
        )
        for segment in read.source_segments
        if segment.start < stop and segment.stop > start
    ] or None
    original = getattr(source, "_read_source", None)
    if original is not None:
        source._read_source = _ReadSource(
            original.header,
            original.start + start,
            original.start + stop,
            tuple(original.channels[index] for index in channels),
            original.signal_header,
        )
    field = ("e_" if isinstance(read.signals, ExpandedSignals) else "") + (
        "p_signal" if read.signals.kind == "physical" else "d_signal"
    )
    for name in ("p_signal", "d_signal", "e_p_signal", "e_d_signal"):
        setattr(source, name, None)
    setattr(source, field, list(values) if isinstance(values, tuple) else values)
    source.init_value = [None] * len(channels)
    source.checksum = [None] * len(channels)
    return _edited_result(
        _from_record(
            source,
            read.signals.kind,
            isinstance(read.signals, ExpandedSignals),
            mask=mask,
            write_formats=tuple(read._write_formats[index] for index in channels),
        )
    )
