"""Write a multi-segment record one segment at a time."""

from __future__ import annotations

import contextlib
import datetime
import math
import os
import shutil
import tempfile
import warnings
from fractions import Fraction

import numpy as np

from wfdb._warnings import _caller_stacklevel
from wfdb.io import _header
from wfdb.io._cloud import check_cloud_write, is_cloud_path, staged_cloud_write
from wfdb.io._coreio import _split_path
from wfdb.io._record_data_edits import _replace_record_metadata
from wfdb.io._segment_write import (
    _layout_signal_line,
    _warn_overwrites,
    _write_layout_lines,
)
from wfdb.io.archive import WFDBArchive, is_archive_path
from wfdb.io.record import _move_files_into_place, read_header
from wfdb.io.signal_values import RecordData

# Default gain used by WFDB when a signal header omits adc_gain or sets it to 0.
_DEFAULT_GAIN = 200.0


class SegmentedRecordWriter:
    """Write a multi-segment record from segments added one at a time.

    Each segment is written to a staging folder as it is added, so only the
    segment being added needs to be in memory. When the writer is closed, it
    writes the layout and master headers and moves the record into place, or
    stores it in a ``.wfdb`` archive. If an error ends a ``with`` block, or
    :meth:`abort` is called, nothing is written.

    Segments can start at any time after the end of the previous segment.
    The writer fills each gap with a ``~`` segment, so that every segment is
    read at its own time. A segment that starts before the previous segment
    ends is an error.

    Parameters
    ----------
    path : str or os.PathLike
        Destination record stem, writable cloud URI, or local ``.wfdb``
        archive path. The name must contain only letters, digits, hyphens
        and underscores, and must be at most 43 characters, so that segment
        names such as ``name_layout`` and ``name_0001`` are valid.
    fs : int or float
        Frame rate of the record, in frames per second. A signal sampled
        faster than this has more than one sample per frame.
    layout : {"variable", "fixed"}, optional
        In a variable layout, the default, segments can have different
        signals, in any order. In a fixed layout, every segment has the same
        signals in the same order.
    start : datetime.datetime, optional
        Start time of the record. By default, the record starts at the start
        time of the first segment. A record without a start time can only
        have segments that follow each other without gaps. Start times can
        have a time zone, but must all have one or all have none. Times with
        a time zone are compared in UTC, and headers give the local time of
        the record's start plus the time since.
    formats : str or sequence of str, optional
        Default storage format for the segments, as for
        :func:`wfdb.write_signals`. A sequence gives one format per signal of
        each segment, so it is only useful when every segment has the same
        signals.
    tolerance : datetime.timedelta, optional
        A segment that starts within this time of the end of the previous
        segment follows it without a gap. This allows for clocks that drift
        slightly. By default, segments follow each other without a gap only
        when the start time rounds to the frame after the previous segment.
    layout_calibration : mapping of str to tuple, optional
        ADC gain and baseline for signals of the layout segment, by signal
        name, such as ``{"II": (400.0, 0)}``. Readers that return digital
        samples for the whole record convert each segment to this scale. By
        default, each signal uses the largest gain it has in any segment, so
        that the conversion loses no precision, with the baseline from that
        segment. Uncalibrated segments use the WFDB default gain of 200 for
        this comparison; a signal that is uncalibrated in every segment stays
        uncalibrated in the layout header. Only used with a variable layout.
    comments : sequence of str, optional
        Comments for the master header.
    header_encoding : {"classic", "json"}, optional
        The encoding of every header file written: the classic text lines (the
        default) or JSON.

    Examples
    --------
    Write two segments separated by a gap of 10 seconds:

    >>> import datetime
    >>> import numpy as np
    >>> import wfdb
    >>> start = datetime.datetime(2020, 1, 1, 12)
    >>> with wfdb.SegmentedRecordWriter("rec", fs=100, formats="16") as writer:
    ...     writer.add(np.zeros((1000, 1)), start=start,
    ...                channel_names=["II"], units=["mV"])
    ...     writer.add(np.zeros((500, 2)),
    ...                start=start + datetime.timedelta(seconds=20),
    ...                channel_names=["II", "Pleth"], units=["mV", "NU"])
    >>> wfdb.read_header("rec").n_frames
    2500
    """

    def __init__(
        self,
        path,
        *,
        fs,
        layout="variable",
        start=None,
        formats=None,
        tolerance=None,
        layout_calibration=None,
        comments=None,
        header_encoding="classic",
    ):
        _header._check_header_encoding(header_encoding)
        if layout not in ("variable", "fixed"):
            raise ValueError("layout must be 'variable' or 'fixed'")
        if (
            isinstance(fs, bool)
            or not isinstance(fs, (int, float, np.integer, np.floating))
            or not math.isfinite(fs)
            or fs <= 0
        ):
            raise ValueError("fs must be a positive finite number")
        if start is not None and not isinstance(start, datetime.datetime):
            raise TypeError("start must be a datetime.datetime")
        if tolerance is None:
            tolerance = datetime.timedelta(0)
        if not isinstance(tolerance, datetime.timedelta) or tolerance < (
            datetime.timedelta(0)
        ):
            raise ValueError("tolerance must be a non-negative datetime.timedelta")
        if layout_calibration is not None and layout != "variable":
            raise ValueError("layout_calibration is only used with a variable layout")
        self._layout_calibration = {}
        for name, value in (layout_calibration or {}).items():
            gain, baseline = value
            if not math.isfinite(gain) or gain <= 0:
                raise ValueError(f"The layout gain of {name!r} must be positive")
            if isinstance(baseline, bool) or int(baseline) != baseline:
                raise ValueError(f"The layout baseline of {name!r} must be an integer")
            self._layout_calibration[name] = (float(gain), int(baseline))
        self._comments = list(comments or ())
        if any(
            not isinstance(comment, str) or not comment.isprintable()
            for comment in self._comments
        ):
            raise ValueError("comments must be printable text")

        destination = os.fspath(path)
        self._archive = is_archive_path(destination)
        if self._archive and is_cloud_path(destination):
            raise ValueError("Writing .wfdb archives to cloud storage is unsupported")
        directory, name = _split_path(destination)
        if self._archive:
            name = name[:-5]
        if _header._RECORD_NAME.fullmatch(name) is None or len(name) > 43:
            raise ValueError(
                "The record name must be 1 to 43 letters, digits, underscores or "
                "hyphens, and must not start with a hyphen"
            )
        check_cloud_write(directory, destination if self._archive else None)

        self._destination = destination
        self._directory = directory
        self._name = name
        self._fs = fs
        self._layout = layout
        self._start = start
        self._formats = formats
        self._tolerance = tolerance
        self._header_encoding = header_encoding

        self._segments = []  # (name, frames), "~" for gaps
        self._frames = 0
        self._data_segments = 0
        self._signals = {}  # name -> [units, samples per frame, [(gain, baseline)]]
        self._signal_order = []
        self._closed = False

        self._stack = contextlib.ExitStack()
        try:
            if self._archive:
                self._staging = self._stack.enter_context(
                    tempfile.TemporaryDirectory(prefix="wfdb-segments-")
                )
            elif is_cloud_path(directory):
                self._staging = self._stack.enter_context(
                    staged_cloud_write(directory, f"{name}.hea")
                )
            else:
                self._directory = directory or os.curdir
                self._staging = self._stack.enter_context(
                    tempfile.TemporaryDirectory(
                        dir=self._directory, prefix=".wfdb-segments-"
                    )
                )
        except BaseException:
            self._stack.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        if exc_type is None:
            self.close()
        else:
            self.abort()
        return False

    @property
    def n_frames(self):
        """Return the number of frames written so far, including gaps."""
        return self._frames

    def add(
        self,
        values,
        *,
        start=None,
        kind="physical",
        formats=None,
        channel_names=None,
        units=None,
        samples_per_frame=None,
        signal_fs=None,
        adc_gain=None,
        baseline=None,
        missing=None,
        comments=None,
        signal_alignment=None,
    ):
        """Add a segment to the record.

        Parameters
        ----------
        values : ndarray, sequence of ndarray, or RecordData
            The samples of the segment, as for :func:`wfdb.write_signals`, or
            a ``RecordData``, which gives its own names, units, signal kind and
            samples per frame.
        start : datetime.datetime, optional
            Start time of the segment. By default, the segment follows the
            previous segment without a gap. It is rounded to the nearest frame
            of the record.
        kind : {"physical", "digital"}, optional
            Interpretation of the values, as for :func:`wfdb.write_signals`.
        formats : str or sequence of str, optional
            Storage format of each signal. Defaults to the writer's formats.
        channel_names, units : sequence of str, optional
            Names and units of the signals. Required unless ``values`` is a
            ``RecordData``. A signal's units and samples per frame must be the
            same in every segment.
        samples_per_frame : sequence of int, optional
            Samples per frame of each signal, for expanded values.
        signal_fs : sequence of float, optional
            Sampling frequency of each signal, instead of
            ``samples_per_frame``. Each must be a whole multiple of the
            record's frame rate.
        adc_gain, baseline : sequence, optional
            Calibration of the signals, as for :func:`wfdb.write_signals`. By
            default, physical values are given a calibration that fits them.
        missing : {"none"}, optional
            As for :func:`wfdb.write_signals`.
        comments : sequence of str, optional
            Comments for the segment header.
        signal_alignment : {"aligned", "raw"}, optional
            As for :meth:`wfdb.RecordData.write`, for a ``RecordData`` with
            skew.
        """
        self._check_open()
        record = isinstance(values, RecordData)
        if record:
            if any(
                argument is not None
                for argument in (
                    channel_names,
                    units,
                    samples_per_frame,
                    signal_fs,
                    missing,
                    comments,
                )
            ):
                raise ValueError(
                    "A RecordData gives its own names, units, samples per frame, "
                    "missing samples and comments"
                )
            metadata = values.metadata
            if metadata.fs != self._fs:
                raise ValueError(
                    f"The segment's sampling frequency ({metadata.fs}) is not the "
                    f"record's ({self._fs})"
                )
            names = [signal.name for signal in metadata.signals]
            signal_units = [signal.units for signal in metadata.signals]
            spf = list(
                getattr(values.signals, "samples_per_frame", None)
                or [1] * metadata.n_signals
            )
            n_frames = metadata.n_frames
        else:
            if channel_names is None or units is None:
                raise ValueError("channel_names and units are required")
            names = list(channel_names)
            signal_units = list(units)
            if signal_fs is not None:
                if samples_per_frame is not None:
                    raise ValueError("Give samples_per_frame or signal_fs, not both")
                signal_fs = list(signal_fs)
                if len(signal_fs) != len(names):
                    raise ValueError("signal_fs must give one value per signal")
                spf = [
                    self._samples_per_frame(name, frequency)
                    for name, frequency in zip(names, signal_fs)
                ]
                if isinstance(values, np.ndarray) and values.ndim == 2:
                    if any(count != 1 for count in spf):
                        raise ValueError(
                            "Signals with more than one sample per frame must be "
                            "given as a sequence of 1D arrays"
                        )
                    samples_per_frame = None
                else:
                    samples_per_frame = spf
            else:
                spf = (
                    list(samples_per_frame)
                    if samples_per_frame is not None
                    else [1] * len(names)
                )
            n_frames = _frame_count(values, spf)
        self._check_signals(names, signal_units, spf)

        offset, record_start = self._offset(start)
        if offset < self._frames:
            raise ValueError(
                f"The segment starts {self._frames - offset} frames before the "
                "previous segment ends"
            )

        self._data_segments += 1
        segment_name = f"{self._name}_{self._data_segments:04d}"
        date, time = self._time_at(offset, record_start)
        formats = self._formats if formats is None else formats
        work = tempfile.mkdtemp(dir=self._staging, prefix=".segment-")
        try:
            target = os.path.join(work, segment_name)
            if record:
                if (values.metadata.base_date, values.metadata.base_time) != (
                    date,
                    time,
                ):
                    values = _replace_record_metadata(values, timing=(date, time))
                values.write(
                    target,
                    signal_alignment=signal_alignment,
                    formats=formats,
                    adc_gain=adc_gain,
                    baseline=baseline,
                    header_encoding=self._header_encoding,
                )
            else:
                from wfdb.io.signal_write import write_signals

                write_signals(
                    target,
                    values,
                    fs=self._fs,
                    kind=kind,
                    formats=formats,
                    channel_names=names,
                    units=signal_units,
                    samples_per_frame=samples_per_frame,
                    adc_gain=adc_gain,
                    baseline=baseline,
                    missing=missing,
                    base_date=date,
                    base_time=time,
                    comments=comments,
                    header_encoding=self._header_encoding,
                )
            header = read_header(target)
            for file_name in os.listdir(work):
                os.replace(
                    os.path.join(work, file_name),
                    os.path.join(self._staging, file_name),
                )
        except BaseException:
            self._data_segments -= 1
            raise
        finally:
            shutil.rmtree(work, ignore_errors=True)

        self._start = record_start
        if offset > self._frames:
            self._segments.append(("~", offset - self._frames))
        self._segments.append((segment_name, n_frames))
        self._frames = offset + n_frames
        for signal in header.signals:
            entry = self._signals.get(signal.name)
            if entry is None:
                entry = [signal.units, signal.samples_per_frame, []]
                self._signals[signal.name] = entry
                self._signal_order.append(signal.name)
            entry[2].append((signal.adc_gain, signal.baseline))

    def close(self):
        """Write the layout and master headers, and move the record into place."""
        if self._closed:
            return
        try:
            if not self._data_segments:
                raise ValueError("No segments were added to the record")
            if self._layout == "variable":
                self._write_layout_header()
            self._write_master_header()
            self._commit()
        except BaseException:
            self.abort()
            raise
        self._closed = True
        self._stack.close()

    def abort(self):
        """Discard everything written so far."""
        if self._closed:
            return
        self._closed = True
        # A staged cloud write uploads only on a clean exit, so exit with an
        # error to discard the staging folder without uploading it.
        error = RuntimeError("The segmented record was not written")
        with contextlib.suppress(RuntimeError):
            self._stack.__exit__(RuntimeError, error, None)

    def _check_open(self):
        if self._closed:
            raise ValueError("The writer is closed")

    def _samples_per_frame(self, name, frequency):
        ratio = frequency / self._fs
        count = round(ratio)
        if count < 1 or not math.isclose(ratio, count, rel_tol=1e-9):
            raise ValueError(
                f"The sampling frequency of {name!r} ({frequency}) is not a whole "
                f"multiple of the record's frame rate ({self._fs})"
            )
        return count

    def _check_signals(self, names, units, spf):
        if not names or len(units) != len(names) or len(spf) != len(names):
            raise ValueError(
                "Each signal must have a name, units and samples per frame"
            )
        if len(set(names)) != len(names):
            raise ValueError("Signal names must be unique within a segment")
        if self._layout == "fixed" and self._signal_order:
            if names != self._signal_order:
                raise ValueError(
                    "Every segment of a fixed-layout record must have the same "
                    f"signals in the same order: {self._signal_order}"
                )
        for name, unit, count in zip(names, units, spf):
            entry = self._signals.get(name)
            if entry is None:
                continue
            if unit != entry[0]:
                raise ValueError(
                    f"The units of {name!r} ({unit!r}) are not the units it has in "
                    f"earlier segments ({entry[0]!r})"
                )
            if count != entry[1]:
                raise ValueError(
                    f"The samples per frame of {name!r} ({count}) are not those it "
                    f"has in earlier segments ({entry[1]})"
                )

    def _offset(self, start):
        """Return a segment's first frame, and the record's start time."""
        if start is None:
            return self._frames, self._start
        if not isinstance(start, datetime.datetime):
            raise TypeError("start must be a datetime.datetime")
        record_start = self._start
        if record_start is None:
            if self._data_segments:
                raise ValueError(
                    "A record without a start time cannot have segments with one"
                )
            record_start = start
        delta = _elapsed(start, record_start)
        if delta < datetime.timedelta(0):
            raise ValueError("The segment starts before the record")
        microseconds = Fraction(delta // datetime.timedelta(microseconds=1))
        exact = microseconds * Fraction(self._fs) / 1_000_000
        offset = math.floor(exact + Fraction(1, 2))
        tolerance = (
            Fraction(self._tolerance // datetime.timedelta(microseconds=1))
            * Fraction(self._fs)
            / 1_000_000
        )
        if offset != self._frames and abs(exact - self._frames) <= tolerance:
            offset = self._frames
        return offset, record_start

    def _time_at(self, offset, record_start):
        if record_start is None:
            return None, None
        # Headers have no time zone, so they give the record's local start
        # time plus the time since. A daylight saving change during the record
        # does not change them.
        moment = record_start.replace(tzinfo=None) + datetime.timedelta(
            seconds=offset / self._fs
        )
        return moment.date(), moment.time()

    def _layout_signal(self, name):
        units, spf, calibrations = self._signals[name]
        if name in self._layout_calibration:
            gain, baseline = self._layout_calibration[name]
            largest = max(
                _effective_gain(segment_gain) for segment_gain, _ in calibrations
            )
            if gain < largest:
                warnings.warn(
                    f"The layout gain of {name!r} ({gain}) is smaller than its gain "
                    f"in a segment ({largest}), so converting that segment to the "
                    "layout scale loses precision",
                    stacklevel=_caller_stacklevel(),
                )
        elif all(segment_gain is None for segment_gain, _ in calibrations):
            gain, baseline = 0, calibrations[0][1]
        else:
            gain, baseline = max(
                calibrations,
                key=lambda item: (_effective_gain(item[0]), item[0] is not None),
            )
            if gain is None:
                gain = _DEFAULT_GAIN
        baseline = 0 if baseline is None else baseline
        return _layout_signal_line(name, gain, baseline, units, spf)

    def _record_fields(self, name, *, segments, frames):
        date, time = self._time_at(0, self._start)
        return {
            "record_name": name,
            "n_seg": segments,
            "n_sig": len(self._signal_order),
            "fs": self._fs,
            "counter_freq": None,
            "base_counter": None,
            "sig_len": frames,
            "base_time": time,
            "base_date": date,
            "comments": self._comments if segments else [],
        }

    def _write_layout_header(self):
        name = f"{self._name}_layout"
        fields = self._record_fields(name, segments=None, frames=0)
        signals = [self._layout_signal(signal) for signal in self._signal_order]
        _write_layout_lines(self._staging, name, fields, signals, self._header_encoding)
        self._segments.insert(0, (name, 0))

    def _write_master_header(self):
        fields = self._record_fields(
            self._name, segments=len(self._segments), frames=self._frames
        )
        fields_to_write = _header._select_record_header_fields(
            fields, multi_segment=True
        )
        lines = _header._serialize_multi_header_lines(
            fields, self._segments, fields_to_write
        )
        _header._write_header_lines(
            self._name, lines, self._staging, None, self._header_encoding
        )

    def _commit(self):
        if self._archive:
            if os.path.exists(self._destination):
                warnings.warn(
                    f"Writing segmented record replaces {self._destination!r}",
                    stacklevel=_caller_stacklevel(),
                )
            with WFDBArchive(self._destination, mode="w") as output:
                for file_name in sorted(os.listdir(self._staging)):
                    output.add_file(os.path.join(self._staging, file_name))
        elif is_cloud_path(self._directory):
            _warn_overwrites(self._directory, os.listdir(self._staging))
        else:
            _warn_overwrites(self._directory, os.listdir(self._staging))
            _move_files_into_place(self._staging, self._directory)


def _effective_gain(gain):
    """Return the numeric gain WFDB uses when converting a signal's samples."""
    return _DEFAULT_GAIN if gain is None else gain


def _elapsed(later, earlier):
    """Return the time from `earlier` to `later`, in UTC for aware times."""
    if (later.tzinfo is None) != (earlier.tzinfo is None):
        raise ValueError("Start times must all have a time zone, or all have none")
    if later.tzinfo is not None:
        # Python subtracts times in the same zone by their clock times, which
        # is wrong across a daylight saving change.
        later = later.astimezone(datetime.UTC)
        earlier = earlier.astimezone(datetime.UTC)
    return later - earlier


def _frame_count(values, spf):
    """Return the number of frames in uniform or expanded values."""
    if isinstance(values, np.ndarray) and values.ndim == 2:
        return values.shape[0]
    arrays = list(values)
    if not arrays or len(arrays) != len(spf):
        raise ValueError("values must give one array per signal")
    lengths = {len(array) // count for array, count in zip(arrays, spf)}
    if len(lengths) != 1 or any(
        len(array) % count for array, count in zip(arrays, spf)
    ):
        raise ValueError(
            "Each signal must have its samples per frame times the same number of "
            "frames"
        )
    return lengths.pop()
