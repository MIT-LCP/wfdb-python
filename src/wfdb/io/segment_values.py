"""Selected multi-segment reads that retain source segment boundaries."""

from __future__ import annotations

import contextlib
import datetime
import os
from dataclasses import dataclass, replace
from typing import Literal

import numpy as np

from wfdb.io import _header
from wfdb.io._read_model import (
    _adjust_time,
    _metadata_for_view,
    _ReadModel,
    read_single_segment,
)
from wfdb.io.archive import WFDBArchive, is_archive_path
from wfdb.io.headers import MultiSegmentHeader, SingleSegmentHeader, _from_parsed_header
from wfdb.io.metadata import (
    ChannelMetadata,
    LogicalSignalMetadata,
    SignalStorageMetadata,
)
from wfdb.io.record import SourceSelection
from wfdb.io.signal_values import ExpandedSignals, RecordData, _from_read_model


@dataclass(frozen=True)
class SegmentedRecordMetadata:
    """Describe the selected master view, apart from its source header.

    ``channel_names`` and ``samples_per_frame`` describe the requested
    channels in master order. ``kind`` and ``signal_layout`` describe the
    loaded values, while ``SegmentedRecordData.layout`` is fixed or variable.
    The source header retains its original fields.
    """

    record_name: str
    n_frames: int
    fs: float | int
    channel_names: tuple[str | None, ...]
    samples_per_frame: tuple[int, ...]
    kind: Literal["physical", "digital"] | None
    signal_layout: Literal["uniform", "expanded"] | None
    counter_frequency: float | None
    base_counter: float | None
    base_date: datetime.date | None
    base_time: datetime.time | None
    comments: tuple[str, ...]
    channels: tuple[ChannelMetadata, ...] = ()

    @property
    def n_signals(self) -> int:
        """Return the number of selected master channels."""
        return len(self.channel_names)

    @property
    def base_datetime(self) -> datetime.datetime | None:
        """Return the selected start when both a date and time exist."""
        if self.base_date is None or self.base_time is None:
            return None
        return datetime.datetime.combine(self.base_date, self.base_time)


def _selected_master_metadata(
    source_header: MultiSegmentHeader,
    channel_header: SingleSegmentHeader,
    selection: SourceSelection,
    kind: Literal["physical", "digital"] | None,
    signal_layout: Literal["uniform", "expanded"] | None,
) -> SegmentedRecordMetadata:
    """Build selected metadata from the persisted source fields."""
    selected_date, selected_time = _adjust_time(
        source_header.base_date,
        source_header.base_time,
        source_header.fs,
        selection.start,
    )
    return SegmentedRecordMetadata(
        record_name=source_header.record_name,
        n_frames=selection.stop - selection.start,
        fs=source_header.fs,
        channel_names=tuple(
            channel_header.signals[channel].name for channel in selection.channels
        ),
        samples_per_frame=tuple(
            (channel_header.signals[channel].samples_per_frame or 1)
            if signal_layout == "expanded"
            else 1
            for channel in selection.channels
        ),
        kind=kind,
        signal_layout=signal_layout,
        counter_frequency=source_header.counter_frequency,
        base_counter=(
            source_header.base_counter
            + selection.start
            * (
                source_header.counter_frequency
                if source_header.counter_frequency is not None
                else source_header.fs
            )
            / source_header.fs
            if source_header.base_counter is not None
            else None
        ),
        base_date=selected_date,
        base_time=selected_time,
        comments=source_header.comments,
        channels=tuple(
            ChannelMetadata(
                logical=LogicalSignalMetadata(
                    name=signal.name,
                    units=signal.units,
                    adc_gain=signal.adc_gain,
                    baseline=signal.baseline,
                ),
                storage=SignalStorageMetadata(
                    file_name=signal.file_name,
                    format=signal.format,
                    samples_per_frame=signal.samples_per_frame,
                    byte_offset=signal.byte_offset,
                    adc_res=signal.adc_res,
                    adc_zero=signal.adc_zero,
                    init_value=signal.init_value,
                    checksum=signal.checksum,
                    block_size=signal.block_size,
                ),
            )
            for channel in selection.channels
            for signal in (channel_header.signals[channel],)
        ),
    )


@dataclass(frozen=True, eq=False)
class SegmentData:
    """Describe one selected source segment in master-record frame coordinates.

    ``data`` is ``None`` only for a ``~`` gap. A real segment can have a
    zero-channel ``RecordData`` when it lacks the requested channels.
    ``master_start`` and ``master_stop`` are absolute master-record frames;
    ``RecordData.source_segments`` instead uses offsets in the combined view.
    """

    name: str
    master_start: int
    master_stop: int
    data: RecordData | None

    @property
    def n_frames(self) -> int:
        """Return the number of selected frames in this segment."""
        return self.master_stop - self.master_start


@dataclass(frozen=True, eq=False)
class SegmentedRecordData:
    """Hold an eager selected read with its source segment boundaries.

    ``source_header`` describes the master file. ``channel_header`` is the
    variable-layout header or the first non-gap header for fixed layout.
    Segment ranges are clipped to ``source_selection`` but use absolute
    master-record frame offsets. ``metadata`` describes the selected master
    view, including its shifted start time and requested channels.
    """

    source_header: MultiSegmentHeader
    channel_header: SingleSegmentHeader
    source_selection: SourceSelection
    segments: tuple[SegmentData, ...]
    metadata: SegmentedRecordMetadata

    def __setstate__(self, state: dict) -> None:
        """Restore selected metadata absent from 5.18 and 6.0 pickles."""
        self.__dict__.update(state)
        if "metadata" in state and "channels" not in vars(self.metadata):
            channels = _selected_master_metadata(
                self.source_header,
                self.channel_header,
                self.source_selection,
                self.metadata.kind,
                self.metadata.signal_layout,
            ).channels
            object.__setattr__(self.metadata, "channels", channels)
        if "metadata" not in state:
            first_data = next(
                (segment.data for segment in self.segments if segment.data is not None),
                None,
            )
            kind = first_data.signals.kind if first_data is not None else None
            signal_layout = (
                "expanded"
                if first_data is not None
                and isinstance(first_data.signals, ExpandedSignals)
                else "uniform"
                if first_data is not None
                else None
            )
            object.__setattr__(
                self,
                "metadata",
                _selected_master_metadata(
                    self.source_header,
                    self.channel_header,
                    self.source_selection,
                    kind,
                    signal_layout,
                ),
            )

    @property
    def layout(self) -> str:
        """Return ``"fixed"`` or ``"variable"`` from the master header."""
        return self.source_header.layout

    @property
    def n_frames(self) -> int:
        """Return the number of selected master-record frames."""
        return self.metadata.n_frames

    def with_segment(self, index: int, data: RecordData) -> SegmentedRecordData:
        """Return a container with one real segment's data replaced.

        The replacement must have the same frame count, sampling frequency,
        signal kind, and signal layout. A fixed-layout segment must retain
        every selected channel in master order and its samples per frame.
        A variable-layout segment may contain any subset of the selected
        master channels in any order. Gaps cannot be replaced by this method.
        The replacement ``RecordData`` is kept by reference; use its
        ``with_values`` method first when independent sample arrays are needed.

        Parameters
        ----------
        index : int
            Position of a real segment in ``segments``.
        data : RecordData
            Replacement selected segment data.

        Returns
        -------
        SegmentedRecordData
            A new container with the validated replacement.
        """
        if isinstance(index, bool) or not isinstance(index, int):
            raise TypeError("index must be an integer segment position")
        segment = self.segments[index]
        if segment.data is None:
            raise ValueError("Cannot replace a gap with segment data")
        if not isinstance(data, RecordData):
            raise TypeError("data must be a RecordData")
        if data.metadata.n_frames != segment.n_frames:
            raise ValueError("Replacement segment frame count must match its range")
        if data.metadata.fs != self.metadata.fs:
            raise ValueError("Replacement segment sampling frequency must match master")
        if data.signals.kind != self.metadata.kind:
            raise ValueError("Replacement segment signal kind must match master")
        expanded = isinstance(data.signals, ExpandedSignals)
        if expanded != (self.metadata.signal_layout == "expanded"):
            raise ValueError("Replacement segment signal layout must match master")

        names = tuple(signal.name for signal in data.metadata.signals)
        if expanded:
            if len(data.signals.values) != len(names) or any(
                len(values) != segment.n_frames * spf
                for values, spf in zip(
                    data.signals.values, data.signals.samples_per_frame
                )
            ):
                raise ValueError("Replacement segment values must match its metadata")
        elif data.signals.values.shape != (segment.n_frames, len(names)):
            raise ValueError("Replacement segment values must match its metadata")
        if self.layout == "fixed":
            if names != self.metadata.channel_names:
                raise ValueError(
                    "Fixed-layout segment channels must match master order"
                )
            samples_per_frame = (
                data.signals.samples_per_frame if expanded else (1,) * len(names)
            )
            if samples_per_frame != self.metadata.samples_per_frame:
                raise ValueError(
                    "Fixed-layout segment samples per frame must match master"
                )
        else:
            if any(name not in self.metadata.channel_names for name in names):
                raise ValueError("Variable-layout segment channels must be in master")
            if expanded and any(
                spf
                != self.metadata.samples_per_frame[
                    self.metadata.channel_names.index(name)
                ]
                for name, spf in zip(names, data.signals.samples_per_frame)
            ):
                raise ValueError(
                    "Variable-layout segment samples per frame must match master"
                )

        entries = list(self.segments)
        entries[index] = replace(segment, data=data)
        return replace(self, segments=tuple(entries))

    def shift_time(self, delta: datetime.timedelta) -> SegmentedRecordData:
        """Shift the selected master start and each segment's stated time.

        Source headers remain unchanged as provenance. A segment without a
        stated date or time remains without one; the future writer derives
        its output time from the selected master start and segment offset.
        This does not change comments or annotations.

        Parameters
        ----------
        delta : datetime.timedelta
            Signed amount to add to stated dates and times.

        Returns
        -------
        SegmentedRecordData
            A new container with shifted selected times.
        """
        from wfdb.io._record_data_edits import _shift_base_time

        date, time = _shift_base_time(
            self.metadata.base_date, self.metadata.base_time, delta
        )
        entries = tuple(
            replace(segment, data=segment.data.shift_time(delta))
            if segment.data is not None
            and (
                segment.data.metadata.base_date is not None
                or segment.data.metadata.base_time is not None
            )
            else segment
            for segment in self.segments
        )
        return replace(
            self,
            metadata=replace(self.metadata, base_date=date, base_time=time),
            segments=entries,
        )

    def write(
        self,
        path,
        *,
        signal_alignment=None,
        formats=None,
        annotations=None,
        header_encoding="classic",
    ) -> None:
        """Write the selected segments as a multi-segment WFDB record.

        The destination is a local record stem, a supported cloud URI, or a
        local ``.wfdb`` archive. Segment names are generated from the
        destination name. Real segments with no selected channels are written
        as ``~`` gaps of the same length.

        Parameters
        ----------
        path : str or os.PathLike
            Destination record stem, supported cloud URI, or local
            ``.wfdb`` archive.
        signal_alignment : {"aligned", "raw"}, optional
            Required when any written segment has nonzero skew, with the
            same meaning as for ``RecordData.write``.
        formats : str or sequence of str, optional
            Target storage format for every channel, or one format per
            selected channel in master order, as for ``write_segments``.
        annotations : mapping of str to Annotation, optional
            Annotation files to write with the record, by annotator name,
            such as ``{"atr": annotation}``. Sample numbers must be relative
            to the start of the written record, including any leading gaps.
        header_encoding : {"classic", "json"}, optional
            The encoding of every header file written.
        """
        from wfdb.io._segment_write import write_segments

        write_segments(
            path,
            self,
            signal_alignment=signal_alignment,
            formats=formats,
            annotations=annotations,
            header_encoding=header_encoding,
        )

    def plot(
        self,
        *,
        time_units="samples",
        title=None,
        figsize=None,
        return_fig=False,
    ):
        """Plot all selected segments on their master-record timeline.

        Segment boundaries are marked, and ``~`` gaps are shaded. Time starts
        at the beginning of the master record, including for a selected window.

        Parameters
        ----------
        time_units : {"samples", "seconds", "minutes", "hours"}, optional
            Units for the master-record time axis.
        title : str, optional
            Figure title. Defaults to the master record name.
        figsize : tuple, optional
            Figure width and height in inches.
        return_fig : bool, optional
            Return the figure instead of showing it.

        Returns
        -------
        matplotlib.figure.Figure or None
            The figure when ``return_fig=True``; otherwise show the plot.
        """
        from wfdb.plot.plot import _plot_segmented_record

        return _plot_segmented_record(
            self,
            time_units=time_units,
            title=title,
            figsize=figsize,
            return_fig=return_fig,
        )


def _empty_segment_model(parsed, start, stop, kind, layout, resolution):
    """Describe a real segment with no selected channels without reading data."""
    fields = parsed.record_fields
    base_date, base_time = _adjust_time(
        fields.base_date, fields.base_time, fields.fs, start
    )
    selected_fields = replace(
        fields,
        n_sig=0,
        sig_len=stop - start,
        base_date=base_date,
        base_time=base_time,
    )
    selected_header = _header._ParsedSingleSegmentHeader(
        selected_fields, (), parsed.comments
    )
    values = (
        ()
        if layout == "expanded"
        else np.empty(
            (stop - start, 0),
            dtype=f"float{resolution}" if kind == "physical" else f"int{resolution}",
        )
    )
    return _ReadModel(
        selected_header=selected_header,
        source_header=parsed,
        source_signal_header=None,
        source_segments=(),
        source_start=start,
        source_stop=stop,
        source_channels=(),
        values=values,
        kind=kind,
        expanded=layout == "expanded",
        raw_alignment=False,
        incomplete_skew_tail=False,
        mask=None,
        metadata=_metadata_for_view(selected_fields, (), parsed.comments, kind, layout),
        write_formats=(),
    )


def read_segments(
    path,
    *,
    layout,
    start=0,
    stop=None,
    channels=None,
    channel_names=None,
    kind="physical",
    signal_alignment="aligned",
    resolution=64,
    missing_channels="error",
) -> SegmentedRecordData:
    """Read a multi-segment record while retaining its selected segments.

    Overlapping data segments are loaded eagerly. Gaps remain entries with
    ``data=None``; the zero-length variable-layout header stays on the
    container as ``channel_header``. A data segment keeps only the requested
    channels it contains, with no padding for channels present elsewhere.

    Parameters
    ----------
    path : str or os.PathLike
        Multi-segment record stem, ``.hea`` filename, URI, or ``.wfdb`` archive.
    layout : {"uniform", "expanded"}
        Required choice of one sample per frame or all channel samples.
    start, stop : int, optional
        First and exclusive last base frame in the master record.
    channels : sequence of int, optional
        Channel indices in ``channel_header``. Cannot be combined with
        ``channel_names``.
    channel_names : sequence of str, optional
        Names in ``channel_header``. Cannot be combined with ``channels``.
    kind : {"physical", "digital"}, optional
        Return physical floating or digital masked integer values.
    signal_alignment : {"aligned", "raw"}, optional
        Apply each segment's channel skew or retain its stored alignment.
    resolution : {8, 16, 32, 64}, optional
        Numeric resolution. Physical reads cannot use 8.
    missing_channels : {"error", "ignore"}, optional
        Reject unknown requested names by default, or skip them.

    Returns
    -------
    SegmentedRecordData
        Source headers, selection, and ordered selected segment entries.

    Raises
    ------
    ValueError
        If ``path`` names a single-segment record or the selection is invalid.

    """
    from wfdb.io.record import (
        READ_URI_PROTOCOLS,
        _check_archive_read_args,
        _check_new_read_options,
        _get_wanted_channels,
        _join_path,
        _normalize_header_filename,
        _normalize_modern_channel_selection,
        _read_header_fields,
        _split_path,
    )

    _check_new_read_options(kind, layout, resolution, start, stop)
    if signal_alignment not in ("aligned", "raw"):
        raise ValueError("signal_alignment must be 'aligned' or 'raw'")
    channels, channel_names = _normalize_modern_channel_selection(
        channels, channel_names, missing_channels
    )
    normalized_path = _normalize_header_filename(path)
    if is_archive_path(normalized_path):
        _check_archive_read_args(normalized_path, None)
        archive_context = WFDBArchive(normalized_path, mode="r")
    else:
        archive_context = contextlib.nullcontext()
    with archive_context as archive:
        parsed = _read_header_fields(normalized_path, None, archive)
        if not isinstance(parsed, _header._ParsedMultiSegmentHeader):
            raise ValueError("read_segments requires a multi-segment record")
        fields = parsed.record_fields
        if fields.sig_len is None:
            raise ValueError("Multi-segment header must state its frame length")
        if stop is None:
            stop = fields.sig_len
        if start >= fields.sig_len:
            raise ValueError("start must be shorter than the record length")
        if stop > fields.sig_len:
            raise ValueError("stop must not exceed the record length")

        dir_name, _ = _split_path(normalized_path)
        if not any(dir_name.startswith(proto) for proto in READ_URI_PROTOCOLS):
            dir_name = os.path.abspath(dir_name)
        headers = {}

        def segment_header(name):
            if name not in headers:
                segment_path = (
                    name if archive is not None else _join_path(dir_name, name)
                )
                header = _read_header_fields(segment_path, None, archive)
                if not isinstance(header, _header._ParsedSingleSegmentHeader):
                    raise ValueError(f"Segment {name!r} must have a single header")
                headers[name] = header
            return headers[name]

        variable = parsed.segments[0].seg_len == 0
        channel_name = (
            parsed.segments[0].seg_name
            if variable
            else next(
                (
                    segment.seg_name
                    for segment in parsed.segments
                    if segment.seg_name != "~"
                ),
                None,
            )
        )
        if channel_name is None:
            raise ValueError(
                "Fixed-layout multi-segment record has no signal-bearing segment"
            )
        channel_parsed = segment_header(channel_name)
        available = [signal.sig_name for signal in channel_parsed.signals]
        if channel_names is not None:
            if missing_channels == "error":
                missing = list(
                    dict.fromkeys(
                        name for name in channel_names if name not in available
                    )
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
        if any(channel < 0 or channel >= fields.n_sig for channel in channels):
            raise ValueError("channels must be indices in the channel header")
        wanted_names = [available[channel] for channel in channels]

        entries = []
        offset = 0
        for number, segment in enumerate(parsed.segments):
            end = offset + segment.seg_len
            if number == 0 and variable:
                continue
            first, last = max(start, offset), min(stop, end)
            if first < last:
                if segment.seg_name == "~":
                    data = None
                else:
                    segment_parsed = segment_header(segment.seg_name)
                    if variable:
                        segment_names = [
                            signal.sig_name for signal in segment_parsed.signals
                        ]
                        local = _get_wanted_channels(wanted_names, segment_names)
                    else:
                        local = channels
                    local_start, local_stop = first - offset, last - offset
                    model = (
                        read_single_segment(
                            segment_parsed,
                            dir_name=dir_name,
                            wfdb_archive=archive,
                            start=local_start,
                            stop=local_stop,
                            channels=local,
                            channel_names=None,
                            missing_channels=missing_channels,
                            kind=kind,
                            layout=layout,
                            signal_alignment=signal_alignment,
                            resolution=resolution,
                        )
                        if local
                        else _empty_segment_model(
                            segment_parsed,
                            local_start,
                            local_stop,
                            kind,
                            layout,
                            resolution,
                        )
                    )
                    data = _from_read_model(model)
                entries.append(SegmentData(segment.seg_name, first, last, data))
            offset = end
        source_header = _from_parsed_header(parsed)
        channel_header = _from_parsed_header(channel_parsed)
        source_selection = SourceSelection(start, stop, tuple(channels))
        return SegmentedRecordData(
            source_header=source_header,
            channel_header=channel_header,
            source_selection=source_selection,
            segments=tuple(entries),
            metadata=_selected_master_metadata(
                source_header, channel_header, source_selection, kind, layout
            ),
        )
