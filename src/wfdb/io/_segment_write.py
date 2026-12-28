"""Write a selected multi-segment view without a legacy MultiRecord."""

from __future__ import annotations

import datetime
import os
import re
import tempfile
import typing
import warnings
from collections.abc import Mapping

from wfdb._warnings import _caller_stacklevel
from wfdb.io import _header
from wfdb.io._cloud import check_cloud_write, is_cloud_path, staged_cloud_write
from wfdb.io._coreio import _fsspec_open, _join_path, _split_path
from wfdb.io._read_model import _adjust_time
from wfdb.io._record_data_edits import _replace_record_metadata
from wfdb.io.archive import WFDBArchive, is_archive_path
from wfdb.io.record import (
    _check_annotation_positions,
    _check_annotations_to_write,
    _move_files_into_place,
)
from wfdb.io.segment_values import SegmentedRecordData

if typing.TYPE_CHECKING:
    from wfdb.io.annotation import Annotation


def _validate_selected_segments(data: SegmentedRecordData) -> None:
    """Check the current entries and master fields before any output exists."""
    metadata = data.metadata
    if metadata.kind not in ("physical", "digital") or metadata.signal_layout not in (
        "uniform",
        "expanded",
    ):
        raise ValueError(
            "Cannot write a segmented read without known signal kind and layout"
        )
    if (
        metadata.n_signals < 1
        or len(data.source_selection.channels) != metadata.n_signals
    ):
        raise ValueError("Selected master must have at least one channel")
    if (
        any(
            not isinstance(name, str)
            or not name
            or name.strip() != name
            or not name.isprintable()
            for name in metadata.channel_names
        )
        or len(set(metadata.channel_names)) != metadata.n_signals
    ):
        raise ValueError(
            "Selected master channel names must be printable, nonempty, and unique"
        )
    if len(metadata.samples_per_frame) != metadata.n_signals or any(
        isinstance(spf, bool) or not isinstance(spf, int) or spf < 1
        for spf in metadata.samples_per_frame
    ):
        raise ValueError("Selected master samples per frame must match channels")
    if any(
        not isinstance(comment, str) or not comment.isprintable()
        for comment in metadata.comments
    ):
        raise ValueError("Selected master comments must be printable text")
    if data.layout not in ("fixed", "variable"):
        raise ValueError("Segmented record layout must be fixed or variable")
    if metadata.n_frames != data.source_selection.stop - data.source_selection.start:
        raise ValueError("Selected master frame count does not match its source range")
    if not data.segments:
        raise ValueError("Selected master has no segments")
    offset = data.source_selection.start
    for index, segment in enumerate(data.segments):
        if segment.master_start != offset or segment.master_stop <= offset:
            raise ValueError("Segment ranges must be contiguous and nonempty")
        offset = segment.master_stop
        if segment.data is not None:
            data.with_segment(index, segment.data)
    if offset != data.source_selection.stop:
        raise ValueError("Segment ranges must cover the selected master")
    if data.layout == "fixed" and not any(
        segment.data is not None and segment.data.metadata.n_signals
        for segment in data.segments
    ):
        raise ValueError(
            "Cannot write a fixed-layout record without a data segment to define "
            "its channels; select a window that includes one"
        )


def _master_formats(data: SegmentedRecordData, formats):
    """Validate a format choice given for all channels or in master order."""
    if formats is None or isinstance(formats, str):
        return formats
    if not isinstance(formats, (list, tuple)):
        raise TypeError("formats must be a string or a sequence of strings")
    if len(formats) != data.metadata.n_signals:
        raise ValueError(
            "formats must contain one value per selected channel, in master order"
        )
    if any(not isinstance(fmt, str) for fmt in formats):
        raise TypeError("formats must contain strings")
    return tuple(formats)


def _segment_formats(data: SegmentedRecordData, formats, segment_data):
    """Map master-order formats to one segment's own channels."""
    if formats is None or isinstance(formats, str):
        return formats
    names = data.metadata.channel_names
    return [
        formats[names.index(signal.name)] for signal in segment_data.metadata.signals
    ]


def _selected_master_time(data: SegmentedRecordData):
    """Return a writable selected start, including a date-only source."""
    metadata = data.metadata
    if metadata.base_date is not None and metadata.base_time is None:
        return _adjust_time(
            metadata.base_date,
            datetime.time(0),
            metadata.fs,
            data.source_selection.start,
        )
    return metadata.base_date, metadata.base_time


def _record_fields(name, data, *, segment_count, frame_count, date, time, comments):
    """Build explicit record-line fields for a master or layout header."""
    metadata = data.metadata
    return {
        "record_name": name,
        "n_seg": segment_count,
        "n_sig": metadata.n_signals,
        "fs": metadata.fs,
        "counter_freq": metadata.counter_frequency if segment_count else None,
        "base_counter": metadata.base_counter if segment_count else None,
        "sig_len": frame_count,
        "base_time": time,
        "base_date": date,
        "comments": comments,
    }


def _layout_signal_line(name, adc_gain, baseline, units, samples_per_frame):
    """Return a layout-segment signal line, which has no signal file."""
    # The name can only follow the ADC resolution, ADC zero, initial value,
    # checksum and block size. Zero means each of these is not given.
    return _header._ParsedSignalLine(
        file_name="~",
        fmt="0",
        samps_per_frame=samples_per_frame,
        skew=None,
        byte_offset=None,
        adc_gain=adc_gain,
        baseline=baseline,
        units=units,
        adc_res=0,
        adc_zero=0,
        init_value=0,
        checksum=0,
        block_size=0,
        sig_name=name,
    )


def _write_layout_lines(staging, name, fields, signals, header_encoding="classic"):
    """Write a variable-layout header from its record fields and signal lines."""
    fields_to_write = _header._select_record_header_fields(fields, multi_segment=False)
    everything = list(range(len(signals)))
    channel_fields = {
        key: everything
        for key in (
            "file_name",
            "fmt",
            "adc_gain",
            "baseline",
            "units",
            "adc_res",
            "adc_zero",
            "init_value",
            "checksum",
            "block_size",
            "sig_name",
        )
    }
    channel_fields["samps_per_frame"] = [
        index for index, signal in enumerate(signals) if signal.samps_per_frame != 1
    ]
    lines = _header._serialize_single_header_lines(
        fields, signals, fields_to_write, channel_fields
    )
    _header._write_header_lines(name, lines, staging, None, header_encoding)


def _write_layout_header(staging, name, data, date, time, header_encoding):
    """Write a selected variable-layout header from explicit channel fields."""
    fields = _record_fields(
        name,
        data,
        segment_count=None,
        frame_count=0,
        date=date,
        time=time,
        comments=(),
    )
    signals = []
    for channel, source_index in enumerate(data.source_selection.channels):
        source = data.channel_header.signals[source_index]
        signals.append(
            _layout_signal_line(
                data.metadata.channel_names[channel],
                source.adc_gain or 200,
                source.baseline if source.baseline is not None else 0,
                source.units or "mV",
                data.metadata.samples_per_frame[channel],
            )
        )
    _write_layout_lines(staging, name, fields, signals, header_encoding)


def _write_master_header(staging, name, data, segments, date, time, header_encoding):
    """Write the output master header using selected, not source, metadata."""
    fields = _record_fields(
        name,
        data,
        segment_count=len(segments),
        frame_count=data.n_frames,
        date=date,
        time=time,
        comments=data.metadata.comments,
    )
    fields_to_write = _header._select_record_header_fields(fields, multi_segment=True)
    lines = _header._serialize_multi_header_lines(fields, segments, fields_to_write)
    # The older multi-header serializer omits this closing parenthesis.
    lines[0] = _header._record_header_line(fields, fields_to_write, close_counter=True)
    _header._write_header_lines(name, lines, staging, None, header_encoding)


def _write_staged_files(
    staging,
    name,
    data,
    signal_alignment,
    formats,
    header_encoding,
    checked_annotations=(),
):
    """Encode annotations, segments, then layout and master headers in staging."""
    if checked_annotations:
        from wfdb.io.annotation import write_annotations

        for annotator, annotation in checked_annotations:
            write_annotations(os.path.join(staging, f"{name}.{annotator}"), annotation)
    date, time = _selected_master_time(data)
    width = max(4, len(str(len(data.segments))))
    output_segments = []
    for index, segment in enumerate(data.segments, 1):
        if segment.data is None or segment.data.metadata.n_signals == 0:
            output_segments.append(("~", segment.n_frames))
            continue
        segment_name = f"{name}_{index:0{width}d}"
        output_segments.append((segment_name, segment.n_frames))
        current = segment.data
        if date is not None or time is not None:
            segment_date, segment_time = _adjust_time(
                date,
                time,
                data.metadata.fs,
                segment.master_start - data.source_selection.start,
            )
            if (
                current.metadata.base_date,
                current.metadata.base_time,
            ) != (segment_date, segment_time):
                current = _replace_record_metadata(
                    current, timing=(segment_date, segment_time)
                )
        current.write(
            os.path.join(staging, segment_name),
            signal_alignment=signal_alignment,
            formats=_segment_formats(data, formats, current),
            header_encoding=header_encoding,
        )
    if data.layout == "variable":
        layout_name = f"{name}_layout"
        _write_layout_header(staging, layout_name, data, date, time, header_encoding)
        output_segments.insert(0, (layout_name, 0))
    _write_master_header(
        staging, name, data, output_segments, date, time, header_encoding
    )


def _warn_overwrites(directory, names):
    """Warn about destination files that the staged write will replace."""
    existing = []
    for name in names:
        target = _join_path(directory, name)
        if is_cloud_path(directory):
            opened = _fsspec_open(target)
            present = opened.fs.exists(opened.path)
        else:
            present = os.path.exists(target)
        if present:
            existing.append(name)
    if existing:
        warnings.warn(
            "Writing segmented record replaces existing files: " + ", ".join(existing),
            stacklevel=_caller_stacklevel(),
        )


def write_segments(
    path: str | os.PathLike[str],
    data: SegmentedRecordData,
    *,
    signal_alignment: str | None = None,
    formats: str | tuple[str, ...] | list[str] | None = None,
    annotations: Mapping[str, Annotation] | None = None,
    header_encoding: str = "classic",
) -> None:
    """Write a selected segmented view under a new multi-segment record name.

    Every real segment is encoded through ``RecordData.write``. A zero-channel
    real segment becomes a ``~`` gap of the same length. The output starts at
    frame zero, and a selected window's start time becomes the master start.
    Source headers are retained only as provenance, never copied to output.

    Parameters
    ----------
    path : str or os.PathLike
        Local record stem, supported writable cloud URI, or local ``.wfdb``
        archive path.
    data : SegmentedRecordData
        Selected segmented result to write.
    signal_alignment : {"aligned", "raw"}, optional
        Required if a written segment has nonzero skew.
    formats : str or sequence of str, optional
        Target storage format for every channel, or one format per selected
        channel in master order. Each segment receives the formats of the
        channels it contains. Required when a source format cannot be
        written or loaded segments do not establish one format.
    annotations : mapping of str to Annotation, optional
        Annotation files to write with the record, by annotator name, such as
        ``{"atr": annotation}``. Each is written as a file named after the
        record with the annotator as its extension, such as ``100.atr``: in
        the archive for a ``.wfdb`` path, or next to the master header
        otherwise. Sample numbers must be relative to the start of the
        written record (the window's start for a selected window, including
        any leading gaps): read the annotations of a selection with
        ``relative_samples=True``.
    header_encoding : {"classic", "json"}, optional
        The encoding of every header file written.

    Raises
    ------
    ValueError
        If the selection cannot form a valid record, such as a fixed-layout
        window containing only ``~`` gaps.
    """
    if not isinstance(data, SegmentedRecordData):
        raise TypeError("data must be a SegmentedRecordData")
    if signal_alignment not in (None, "aligned", "raw"):
        raise ValueError("signal_alignment must be 'aligned' or 'raw'")
    _header._check_header_encoding(header_encoding)
    _validate_selected_segments(data)
    formats = _master_formats(data, formats)
    checked_annotations = _check_annotations_to_write(annotations)
    destination = os.fspath(path)
    archive = is_archive_path(destination)
    if archive and is_cloud_path(destination):
        raise ValueError("Writing .wfdb archives to cloud storage is unsupported")
    directory, name = _split_path(destination)
    if archive:
        name = name[:-5]
    if re.fullmatch(r"[A-Za-z0-9_-]+", name) is None:
        raise ValueError(
            "Destination name must contain only letters, digits, hyphens, "
            "and underscores"
        )
    check_cloud_write(directory, destination if archive else None)
    if checked_annotations:
        _check_annotation_positions(checked_annotations, data.n_frames)
    if archive:
        with tempfile.TemporaryDirectory(prefix="wfdb-segments-") as staging:
            _write_staged_files(
                staging,
                name,
                data,
                signal_alignment,
                formats,
                header_encoding,
                checked_annotations,
            )
            if os.path.exists(destination):
                warnings.warn(
                    f"Writing segmented record replaces {destination!r}",
                    stacklevel=_caller_stacklevel(),
                )
            with WFDBArchive(destination, mode="w") as output:
                for file_name in sorted(os.listdir(staging)):
                    with open(os.path.join(staging, file_name), "rb") as source:
                        output.write(file_name, source.read())
    elif is_cloud_path(directory):
        with staged_cloud_write(directory, f"{name}.hea") as staging:
            _write_staged_files(
                staging,
                name,
                data,
                signal_alignment,
                formats,
                header_encoding,
                checked_annotations,
            )
            _warn_overwrites(directory, os.listdir(staging))
    else:
        directory = directory or os.curdir
        with tempfile.TemporaryDirectory(
            dir=directory, prefix=".wfdb-segments-"
        ) as staging:
            _write_staged_files(
                staging,
                name,
                data,
                signal_alignment,
                formats,
                header_encoding,
                checked_annotations,
            )
            _warn_overwrites(directory, os.listdir(staging))
            _move_files_into_place(staging, directory)
