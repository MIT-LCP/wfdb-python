"""Assemble selected multi-segment samples without a mutable MultiRecord."""

import warnings
from dataclasses import replace

import numpy as np

from wfdb.io import _header, _signal
from wfdb.io._read_model import (
    _adjust_time,
    _check_read_inputs,
    _metadata_for_view,
    _ReadModel,
    read_single_segment,
)


def read_multi_segment(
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
    resolution,
    force_channels,
):
    """Decode and flatten one selected multi-segment view."""
    from wfdb.io.record import (
        SourceSegment,
        _get_wanted_channels,
        _join_path,
        _read_header_fields,
    )

    fields = parsed.record_fields
    segments = parsed.segments
    variable = segments[0].seg_len == 0
    headers = {}

    def segment_header(name):
        if name not in headers:
            path = name if wfdb_archive is not None else _join_path(dir_name, name)
            headers[name] = _read_header_fields(path, None, wfdb_archive)
        return headers[name]

    if variable:
        signal_header = segment_header(segments[0].seg_name)
    else:
        first = next(
            (segment.seg_name for segment in segments if segment.seg_name != "~"),
            None,
        )
        if first is None:
            raise ValueError(
                "Fixed-layout multi-segment record has no signal-bearing segment"
            )
        signal_header = segment_header(first)
    reference_header = signal_header
    if not isinstance(signal_header, _header._ParsedSingleSegmentHeader):
        raise ValueError("A segment must have a single-segment header")
    available = [signal.sig_name for signal in signal_header.signals]
    if stop is None:
        stop = fields.sig_len
    if channel_names is not None:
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
        fields.sig_len,
        fields.n_sig,
        start,
        stop,
        channels,
        kind == "physical",
        resolution,
    )
    source_channels = tuple(channels)
    wanted_names = [available[channel] for channel in channels]
    selected = []
    offset = 0
    for number, segment in enumerate(segments):
        length = segment.seg_len
        end = offset + length
        if number == 0 and variable:
            continue
        first = max(start, offset)
        last = min(stop, end)
        if first < last:
            name = segment.seg_name
            local = []
            header = None
            if name != "~":
                header = segment_header(name)
                if not isinstance(header, _header._ParsedSingleSegmentHeader):
                    raise ValueError("A segment must have a single-segment header")
                if variable:
                    segment_names = [signal.sig_name for signal in header.signals]
                    local = _get_wanted_channels(wanted_names, segment_names)
                else:
                    local = channels
            model = None
            if local:
                model = read_single_segment(
                    header,
                    dir_name=dir_name,
                    wfdb_archive=wfdb_archive,
                    start=first - offset,
                    stop=last - offset,
                    channels=local,
                    channel_names=None,
                    missing_channels=missing_channels,
                    kind=kind,
                    layout=layout,
                    signal_alignment="aligned",
                    resolution=resolution,
                )
            selected.append((name, last - first, model))
        offset = end

    if variable and not force_channels:
        present = {
            signal.sig_name
            for _, _, model in selected
            if model is not None
            for signal in model.selected_header.signals
        }
        channels = [channel for channel in channels if available[channel] in present]
        wanted_names = [available[channel] for channel in channels]
    if not variable:
        first_loaded = next(
            (model for _, _, model in selected if model is not None), None
        )
        signal_header = (
            reference_header if first_loaded is None else first_loaded.source_header
        )
    if not channels:
        raise ValueError(
            "No selected channels are present in the requested sample range"
        )

    reference, unset_signal_fields = _reference_signals(
        selected,
        reference_header,
        channels,
        wanted_names,
        variable,
        kind,
        fields.record_name,
    )
    expanded = layout == "expanded"
    frame_count = stop - start
    dtype = np.dtype(f"float{resolution}" if kind == "physical" else f"int{resolution}")
    if kind == "physical":
        fill = [np.nan] * len(reference)
    else:
        fill = []
        for signal in reference:
            marker = _signal._digi_nan(signal.fmt) if signal.fmt is not None else None
            # The mask, not this placeholder, identifies gaps in a format
            # without a reserved missing-sample value.
            if signal.fmt is None:
                fill.append(np.iinfo(dtype).min)
            else:
                fill.append(0 if marker is None else marker)
    if expanded:
        values = [
            np.full(frame_count * (signal.samps_per_frame or 1), item, dtype=dtype)
            for signal, item in zip(reference, fill)
        ]
    else:
        values = np.empty((frame_count, len(reference)), dtype=dtype)
        for channel, item in enumerate(fill):
            values[:, channel] = item
    masks = None

    def mark_missing(channel, first, last, missing):
        nonlocal masks
        if not np.any(missing):
            return
        if masks is None:
            masks = (
                [np.zeros(len(value), dtype=bool) for value in values]
                if expanded
                else np.zeros(values.shape, dtype=bool)
            )
        if expanded:
            masks[channel][first:last] = missing
        else:
            masks[first:last, channel] = missing

    output_start = 0
    source_segments = []
    for name, length, model in selected:
        output_stop = output_start + length
        source_segments.append(SourceSegment(name, output_start, output_stop))
        segment_names = (
            [signal.sig_name for signal in model.selected_header.signals]
            if model is not None
            else []
        )
        for channel, wanted in enumerate(wanted_names):
            local = (
                channel
                if not variable
                else (segment_names.index(wanted) if wanted in segment_names else None)
            )
            factor = reference[channel].samps_per_frame or 1
            first = output_start * factor if expanded else output_start
            last = output_stop * factor if expanded else output_stop
            if model is None or local is None:
                if kind == "digital":
                    mark_missing(channel, first, last, True)
                continue
            source = model.values[local] if expanded else model.values[:, local]
            if variable and kind == "digital":
                source_signal = model.selected_header.signals[local]
                source = _rescale_segment_values(
                    source,
                    None
                    if model.mask is None
                    else model.mask[local]
                    if expanded
                    else model.mask[:, local],
                    source_signal,
                    reference[channel],
                    resolution,
                    wanted,
                    name,
                )
            if expanded:
                values[channel][first:last] = source
                if kind == "digital" and model.mask is not None:
                    mark_missing(channel, first, last, model.mask[local])
            else:
                values[first:last, channel] = source
                if kind == "digital" and model.mask is not None:
                    mark_missing(channel, first, last, model.mask[:, local])
        output_start = output_stop

    if kind == "digital":
        if expanded:
            mask = None if masks is None else tuple(masks)
            _, _, initial, checksums = _signal._digital_feature_values(
                values,
                [signal.samps_per_frame for signal in reference],
                expanded=True,
            )
        else:
            mask = masks
            _, _, initial, checksums = _signal._digital_feature_values(values)
        reference = tuple(
            replace(signal, init_value=item, checksum=checksum)
            for signal, item, checksum in zip(reference, initial, checksums)
        )
    else:
        mask = None
    base_date, base_time = _adjust_time(
        fields.base_date, fields.base_time, fields.fs, start
    )
    selected_fields = replace(
        fields,
        n_seg=None,
        n_sig=len(reference),
        sig_len=frame_count,
        base_date=base_date,
        base_time=base_time,
    )
    selected_header = _header._ParsedSingleSegmentHeader(
        selected_fields, tuple(reference), parsed.comments
    )
    seen_formats = [set() for _ in reference]
    for _, _, model in selected:
        if model is None:
            continue
        names = [signal.sig_name for signal in model.selected_header.signals]
        for channel, wanted in enumerate(wanted_names):
            local = (
                channel
                if not variable
                else (names.index(wanted) if wanted in names else None)
            )
            if local is None:
                continue
            fmt = model.selected_header.signals[local].fmt
            if fmt not in (None, "0"):
                seen_formats[channel].add(fmt)
    write_formats = tuple(
        next(iter(formats)) if len(formats) == 1 else None for formats in seen_formats
    )
    return _ReadModel(
        selected_header=selected_header,
        source_header=parsed,
        source_signal_header=signal_header,
        source_segments=tuple(source_segments),
        source_start=start,
        source_stop=stop,
        source_channels=source_channels,
        values=tuple(values) if expanded else values,
        kind=kind,
        expanded=expanded,
        raw_alignment=False,
        incomplete_skew_tail=False,
        mask=mask,
        metadata=_metadata_for_view(
            selected_fields, reference, parsed.comments, kind, layout
        ),
        write_formats=write_formats,
        source_layout="variable" if variable else "fixed",
        unset_signal_fields=unset_signal_fields,
        segment_headers=tuple(headers.items()),
        loaded_source_channels=tuple(channels),
    )


def _reference_signals(
    selected, signal_header, channels, wanted_names, variable, kind, record_name
):
    """Choose flattened channel declarations from the loaded segments."""
    if not variable:
        first = next((model for _, _, model in selected if model is not None), None)
        signals = (
            first.selected_header.signals
            if first is not None
            else tuple(signal_header.signals[channel] for channel in channels)
        )
    else:
        signals = tuple(signal_header.signals[channel] for channel in channels)
    result = []
    global_mismatches = set()
    for channel, signal in enumerate(signals):
        values = {name: None for name in ("fmt", "adc_gain", "baseline", "units")}
        if not variable:
            values = {name: getattr(signal, name) for name in values}
        else:
            mismatched = set()
            for _, _, model in selected:
                if model is None:
                    continue
                names = [entry.sig_name for entry in model.selected_header.signals]
                if wanted_names[channel] not in names:
                    continue
                entry = model.selected_header.signals[
                    names.index(wanted_names[channel])
                ]
                for name in values:
                    if kind == "digital" and name in ("adc_gain", "baseline", "units"):
                        continue
                    item = getattr(entry, name)
                    if values[name] is None:
                        values[name] = item
                    elif values[name] != item:
                        if kind == "digital":
                            raise ValueError(
                                f"Cannot combine {record_name} as digital values: "
                                f"channel {wanted_names[channel]!r} has different "
                                f"{name} across segments ({values[name]!r} and "
                                f"{item!r})"
                            )
                        mismatched.add(name)
                if entry.samps_per_frame != signal.samps_per_frame:
                    raise ValueError(
                        f"Incorrect samples per frame ({entry.samps_per_frame} "
                        f"!= {signal.samps_per_frame}) for signal "
                        f"{wanted_names[channel]} in segment "
                        f"{model.source_header.record_fields.record_name} "
                        f"of {record_name}"
                    )
            for name in mismatched:
                values[name] = None
            global_mismatches.update(mismatched)
            if kind == "digital":
                values.update(
                    adc_gain=signal.adc_gain,
                    baseline=signal.baseline,
                    units=signal.units,
                )
        result.append(
            replace(
                signal,
                file_name=None,
                skew=None,
                byte_offset=None,
                adc_res=None,
                adc_zero=None,
                init_value=None,
                checksum=None,
                block_size=None,
                **values,
            )
        )
    if global_mismatches:
        result = [
            replace(signal, **{name: None for name in global_mismatches})
            for signal in result
        ]
    return tuple(result), tuple(sorted(global_mismatches))


def _rescale_segment_values(
    source, missing, segment, layout, resolution, channel_name, segment_name
):
    """Map valid segment integers to the layout calibration as WFDB C does."""
    scale = layout.adc_gain / segment.adc_gain
    if scale == 1 and layout.baseline == segment.baseline:
        return source
    if scale < 1:
        warnings.warn(
            f"Loss of precision in channel {channel_name!r} in segment "
            f"{segment_name!r}: calibration scale {scale:g} is below 1",
            RuntimeWarning,
            stacklevel=2,
        )
    valid = np.ones(source.shape, dtype=bool)
    if missing is not None:
        valid &= ~np.broadcast_to(missing, source.shape)
    converted = np.empty(source.shape, dtype=f"int{resolution}")
    converted[~valid] = 0
    if not np.any(valid):
        return converted
    adjusted = np.floor(
        source[valid].astype(np.float64) * scale
        + layout.baseline
        - scale * segment.baseline
        + 0.5
    )
    dtype = np.iinfo(converted.dtype)
    if (
        not np.all(np.isfinite(adjusted))
        or np.any(adjusted < dtype.min)
        or np.any(adjusted > dtype.max)
    ):
        raise ValueError(
            f"Rescaled channel {channel_name!r} in segment {segment_name!r} "
            f"does not fit the requested digital resolution {resolution}"
        )
    converted[valid] = adjusted.astype(converted.dtype)
    return converted
