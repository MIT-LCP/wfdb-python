"""Split timestamped samples into segments."""

from __future__ import annotations

import datetime
from dataclasses import dataclass
from typing import Literal

import numpy as np

# Rounding slack, in frames, for half-frame boundaries of times in seconds. An
# interval of exactly half a frame can land either side of 0.5 in floating
# point, depending on the magnitude of the times: [2.001, 2.002] at 500 Hz is
# 0.49999999999994493 frames, while [0.0, 0.001] is exactly 0.5. Frames from
# sequence numbers are computed from integer ticks, so they need no slack.
_SLACK = 1e-6
# Bound temporary arrays when comparing successive samples.
_INTERVAL_BLOCK_SIZE = 65536


@dataclass(frozen=True)
class TimedSegment:
    """A run of samples that can be written as one segment.

    .. note::

        Like :func:`wfdb.split_segments`, this class is provisional, and its
        attributes may change in a minor release.

    Attributes
    ----------
    start, stop : int
        The segment's samples are among ``times[start:stop]`` of the input.
    samples : ndarray
        Index of each of the segment's samples in the input. Samples left out
        because no channel is present are not included.
    frame : int
        The segment's first frame, counted from the first sample.
    start_time : datetime.datetime, datetime.timedelta or float
        Time of the segment's first frame: the time of the first sample plus
        ``frame / fs``, in the form of the input times. Because frames are
        counted from the intervals between samples, or from the sequence
        numbers, this can differ from the time given for the segment's first
        sample, ``times[start]``. For datetimes, passing it to
        :meth:`wfdb.SegmentedRecordWriter.add` puts the segment at ``frame``.
        For time differences or numbers, add it to the start of the record,
        as in ``record_start + segment.start_time`` or
        ``record_start + datetime.timedelta(seconds=segment.start_time)``.
    n_frames : int
        Number of frames in the segment, including filled gaps.
    frames : ndarray
        Frame of each of the segment's samples, counted from the start of the
        segment.
    reason : {"start", "gap", "break", "channels", "max_duration"}
        Why the segment starts: at the start of the data (``"start"``), after
        a gap (``"gap"``), at a caller-supplied break (``"break"``), after a
        change in the channels that are present (``"channels"``), or because
        the previous segment reached ``max_duration`` (``"max_duration"``).
        When more than one applies at the same sample, ``"break"`` takes
        precedence over ``"gap"`` and ``"channels"``, and ``"gap"`` takes
        precedence over ``"channels"``.
    gap_frames : int or None
        For any segment that follows a gap (regardless of ``reason``), the size
        of the preceding gap in frames, measured from the sequence numbers if
        given or from the times otherwise. Each intervening sample without
        any channel accounts for at least one frame. ``None`` for the first
        segment or when the segment follows the previous one directly.
    gap_seconds : float or None
        For any segment that follows a gap (regardless of ``reason``), the size
        of the preceding gap in seconds, measured from the sequence numbers if
        given or from the times otherwise. The minimum is one frame period
        per intervening sample without any channel. ``None`` for the first
        segment or when the segment follows the previous one directly.
    """

    start: int
    stop: int
    samples: np.ndarray
    frame: int
    start_time: datetime.datetime | datetime.timedelta | float
    n_frames: int
    frames: np.ndarray
    reason: Literal["start", "gap", "break", "channels", "max_duration"] = "start"
    gap_frames: int | None = None
    gap_seconds: float | None = None

    def fill(self, values):
        """Return the segment's values, with missing samples in its gaps.

        Parameters
        ----------
        values : ndarray
            Values for every input sample, with one row per sample, as a 1D
            array or a 2D array with one column per channel.

        Returns
        -------
        ndarray
            A float array with ``n_frames`` rows. Frames without a sample are
            NaN, which the writers store as missing samples.
        """
        values = np.asarray(values)
        selected = values[self.samples]
        filled = np.full((self.n_frames,) + selected.shape[1:], np.nan)
        filled[self.frames] = selected
        return filled


def split_segments(
    times,
    *,
    fs,
    max_gap=None,
    max_duration=None,
    channels_present=None,
    sequence=None,
    sequence_fs=None,
    breaks=None,
):
    """Split timestamped samples into segments.

    Data exported from monitoring systems often come as samples with
    timestamps, with gaps and changes in the signals that are recorded. This
    finds where each segment of a multi-segment record should start and end,
    so that each can be written with :class:`wfdb.SegmentedRecordWriter`.

    .. note::

        This function is provisional. How it finds gaps, its arguments and
        the attributes of :class:`TimedSegment` may change in a minor
        release, as it gains ways to use more of what a source says about
        its samples.

    Each sample is placed in a frame of the record, and a sample more than
    one frame after the previous one leaves a gap. By default, every gap
    starts a new segment. A gap of up to ``max_gap`` can instead be kept in
    its segment, as missing samples. Segments split at ``max_duration``, or
    where the channels change without a gap, follow each other without a
    gap. Each segment's ``start_time`` is the time of its first frame, so the
    segments can be given to :class:`wfdb.SegmentedRecordWriter` in order.

    **With sequence numbers.** If the source gives a sequence number for each
    sample, such as a count of clock ticks kept by the device that acquired
    it, pass them as ``sequence``. Frames are then counted from the sequence
    numbers, and a jump in the sequence numbers is a gap. The times are only
    used to give the record's start time, from the time of its first sample,
    so they may jump or go backwards, as they do when a clock is adjusted,
    without creating a gap.

    **With times only.** Frames are counted from the interval between each
    sample and the next. An interval of about one frame (from half a frame to
    one and a half frames) is the next frame, so clock drift does not build
    up within a segment. A longer interval is a gap of the number of frames
    it rounds to. After a gap that starts a new segment, the count starts
    again from the time of the next sample, so clock drift does not build up
    across a long record.

    Finding gaps from times alone is a heuristic. A jump in the times does
    not always mean that samples are missing: the clock may have been
    adjusted, or the times may not match when the samples were acquired.
    And samples can be missing without a jump that is large enough to see.
    Where the source gives sequence numbers, or says which samples are
    missing or invalid, use that information instead, or check the segments
    against it. Filling gaps with ``max_gap`` relies most on the times being
    right, so it is off by default.

    Parameters
    ----------
    times : sequence or ndarray of datetimes, time differences or numbers
        Time of each sample, in increasing order unless ``sequence`` is
        given. Datetimes can be ``datetime.datetime`` or ``datetime64``, and
        time differences, such as from a clock that starts at 0,
        ``datetime.timedelta`` or ``timedelta64`` of any unit. Numbers are in
        seconds.
        Datetimes can have a time zone, but must all have one or all have
        none. Times with a time zone are compared in UTC, and segment start
        times are given in the time zone of the first.
    fs : int or float
        Frame rate of the record, in frames per second.
    max_gap : datetime.timedelta, numpy.timedelta64 or float, optional
        Longest gap to fill with missing samples. A longer gap starts a new
        segment. By default, every gap starts a new segment.
    max_duration : datetime.timedelta, numpy.timedelta64 or float, optional
        Longest duration of a segment. A segment that would be longer is
        split into segments of at most this duration. For both limits, numbers
        are seconds and NumPy time differences must have a fixed-length unit.
    channels_present : ndarray of bool, optional
        Which channels have a value for each sample, with one row per sample
        and one column per channel. A new segment starts wherever the set of
        channels changes. Samples without any channel are left out, as gaps.
        Between retained samples, each such row leaves at least one missing
        frame, including when comparing the gap with ``max_gap``.
    sequence : ndarray of int, optional
        Sequence number of each sample, in increasing order, counting ticks
        of the clock that acquired the samples.
    sequence_fs : int or float, optional
        Ticks of ``sequence`` per second. Required with ``sequence``.
    breaks : ndarray of bool, optional
        One boolean per sample, with ``True`` where a new segment must start.
        Applied alongside gaps, channel changes and ``max_duration``. A break
        at the first kept sample (or before it) has no effect. Segments after
        a break start from the time, or sequence number, of their first
        sample.

    Returns
    -------
    list of TimedSegment
        The segments, in order.

    Raises
    ------
    ValueError
        If the times, or the sequence numbers if given, are not increasing,
        or two samples are in the same frame.

    Examples
    --------
    Samples at 10 Hz with a gap of 0.3 seconds and a gap of 5 seconds:

    >>> import numpy as np
    >>> import wfdb
    >>> times = np.r_[np.arange(10), np.arange(13, 20), np.arange(70, 80)] / 10
    >>> segments = wfdb.split_segments(times, fs=10, max_gap=1)
    >>> [(segment.start_time, segment.n_frames) for segment in segments]
    [(0.0, 20), (7.0, 10)]
    >>> segments[0].fill(np.ones(len(times)))[8:14]
    array([ 1.,  1., nan, nan, nan,  1.])

    The same samples with sequence numbers in milliseconds, from a clock that
    was set back by 2 seconds after the first gap:

    >>> sequence = np.round(times * 1000).astype(int)
    >>> times[10:] -= 2
    >>> segments = wfdb.split_segments(
    ...     times, fs=10, max_gap=1, sequence=sequence, sequence_fs=1000
    ... )
    >>> [(segment.start_time, segment.n_frames) for segment in segments]
    [(0.0, 20), (7.0, 10)]
    """
    if (
        isinstance(fs, bool)
        or not isinstance(fs, (int, float, np.integer, np.floating))
        or not np.isfinite(fs)
        or fs <= 0
    ):
        raise ValueError("fs must be a positive finite number")
    # A NumPy float32 can round frame / fs to a different frame on long records.
    fs = float(fs)
    origin, seconds, as_datetime = _seconds(times)
    n_samples = len(seconds)
    max_gap = _duration(max_gap, "max_gap")
    max_duration = _duration(max_duration, "max_duration")
    max_frames = None
    if max_duration is not None:
        max_frames = int(np.floor(max_duration * fs + 1e-9))
        if max_frames < 1:
            raise ValueError("max_duration must be at least one frame")

    present = None
    if channels_present is not None:
        present = np.asarray(channels_present, dtype=bool)
        if present.ndim != 2 or present.shape[0] != n_samples:
            raise ValueError(
                "channels_present must have one row per sample and one column "
                "per channel"
            )

    user_breaks_all = None
    if breaks is not None:
        user_breaks_all = np.asarray(breaks)
        if user_breaks_all.shape != (n_samples,) or not np.issubdtype(
            user_breaks_all.dtype, np.bool_
        ):
            raise ValueError("breaks must have one bool for each sample")

    if sequence is None:
        if sequence_fs is not None:
            raise ValueError("sequence_fs is only used with sequence")
        _check_increasing(np.diff(seconds) * fs, "times", _SLACK)
    else:
        record_frames = _sequence_frames(sequence, sequence_fs, fs, n_samples)

    kept = (
        np.arange(n_samples) if present is None else np.flatnonzero(present.any(axis=1))
    )
    if kept.size == 0:
        return []
    if user_breaks_all is None:
        user_breaks = np.zeros(kept.size - 1, dtype=bool)
    elif kept.size == n_samples:
        user_breaks = user_breaks_all[1:]
    else:
        # Include breaks after each kept sample up to and including the next.
        # Shift by one so the kept indices start these ranges.
        user_breaks = np.logical_or.reduceat(
            user_breaks_all[1 : kept[-1] + 1], kept[:-1]
        )

    first_time = seconds[kept[0]]
    # The input rows of the samples, if rows without channels were left out
    skipped_from = kept if kept.size < n_samples else None
    if sequence is None:
        # _seconds already gives times relative to the first sample.
        if kept.size != n_samples:
            seconds = seconds[kept]
            seconds -= first_time
        record_frames, gap_breaks = _frames_from_times(
            seconds, fs, max_gap, user_breaks, skipped_from
        )
    else:
        # Sequence numbers determine all intervals after the first sample.
        seconds = None
        if kept.size != n_samples:
            record_frames = record_frames[kept]
            record_frames -= record_frames[0]
        gap_breaks = np.empty(kept.size - 1, dtype=bool)
        for start, stop in _interval_blocks(kept.size):
            missing = np.diff(record_frames[start : stop + 1]) - 1
            gaps = missing > 0
            if max_gap is not None:
                gaps &= missing / fs > max_gap + 1e-9
            gap_breaks[start:stop] = gaps

    segment_breaks = gap_breaks | user_breaks
    if present is not None:
        for start, stop in _interval_blocks(kept.size):
            rows = present[kept[start : stop + 1]]
            segment_breaks[start:stop] |= np.any(rows[1:] != rows[:-1], axis=1)

    run_starts = np.r_[0, np.flatnonzero(segment_breaks) + 1]
    run_stops = np.r_[run_starts[1:], kept.size]
    segments = []
    for run_start, run_stop in zip(run_starts.tolist(), run_stops.tolist()):
        frames = record_frames[run_start:run_stop]
        first = 0
        while first < frames.size:
            last = frames.size
            if max_frames is not None:
                stop_frame = int(frames[first]) + max_frames
                last = int(np.searchsorted(frames, stop_frame, side="left"))
            sample_idx = run_start + first
            if first > 0:
                reason = "max_duration"
            elif run_start == 0:
                reason = "start"
            elif user_breaks[run_start - 1]:
                reason = "break"
            elif gap_breaks[run_start - 1]:
                reason = "gap"
            else:
                reason = "channels"
            seg_gap_frames, seg_gap_seconds = _gap_before(
                sample_idx, record_frames, seconds, fs, skipped_from
            )
            segments.append(
                _segment(
                    kept[run_start + first : run_start + last],
                    frames[first:last],
                    fs,
                    origin,
                    first_time,
                    as_datetime,
                    reason,
                    seg_gap_frames,
                    seg_gap_seconds,
                )
            )
            first = last
    return segments


def _check_increasing(intervals, name, slack=0.0, *, sequence=None):
    """Check intervals between samples, in frames, from times or sequence.

    ``slack`` is how far, in frames, an interval can be below half a frame.
    """
    if sequence is None:
        backwards = np.flatnonzero(intervals <= 0)
    else:
        # Subtracting 64-bit counters can wrap a backward jump to a positive
        # interval. Compare adjacent values in their original dtype.
        backwards = np.flatnonzero(sequence[1:] <= sequence[:-1])
    if backwards.size:
        index = int(backwards[0]) + 1
        raise ValueError(
            f"The {name} must be increasing, but sample {index} is not after "
            f"sample {index - 1}"
        )
    close = np.flatnonzero(intervals < 0.5 - slack)
    if close.size:
        index = int(close[0]) + 1
        raise ValueError(
            f"Samples {index - 1} and {index} are less than half a frame apart"
        )


def _interval_blocks(n_samples):
    """Yield ranges of intervals. Adjacent blocks share one sample."""
    for start in range(0, n_samples - 1, _INTERVAL_BLOCK_SIZE):
        yield start, min(start + _INTERVAL_BLOCK_SIZE, n_samples - 1)


def _gap_before(i, frames, elapsed, fs, kept=None):
    """Measure a gap only where it will be reported, at a segment start."""
    if i == 0:
        return None, None
    if elapsed is None:
        # With sequence numbers the frame count follows the device clock.
        missing = int(frames[i] - frames[i - 1]) - 1
        return (missing, missing / fs) if missing > 0 else (None, None)
    # A restart after clock drift can move a frame without changing the
    # measured gap. Use the original interval, not the restarted frame count.
    diff = elapsed[i] - elapsed[i - 1]
    if kept is not None:
        # Each skipped row accounts for at least one frame, as in the count.
        diff = max(diff, (kept[i] - kept[i - 1]) / fs)
    interval = diff * fs
    if interval <= 1.5 + _SLACK:
        return None, None
    return int(np.floor(interval + 0.5 + _SLACK)) - 1, float(diff - 1 / fs)


def _frames_from_times(elapsed, fs, max_gap, user_breaks=None, kept=None):
    """Return the frame of each sample, and where gaps end segments.

    ``kept`` gives the input row of each sample, if rows were left out.
    """
    # Store the step to sample i at index i, then accumulate in place.
    record_frames = np.ones(elapsed.size, dtype=np.int64)
    gap_breaks = np.empty(elapsed.size - 1, dtype=bool)
    for start, stop in _interval_blocks(elapsed.size):
        diffs = np.diff(elapsed[start : stop + 1])
        if kept is not None:
            # Each skipped row needs a frame even if jitter shortens the
            # interval. The times can still indicate a longer gap.
            np.maximum(diffs, np.diff(kept[start : stop + 1]) / fs, out=diffs)
        intervals = diffs * fs
        gaps = intervals > 1.5 + _SLACK
        steps = record_frames[start + 1 : stop + 1]
        steps[gaps] = np.floor(intervals[gaps] + 0.5 + _SLACK)
        if max_gap is not None:
            gaps &= diffs - 1 / fs > max_gap + 1e-9
        gap_breaks[start:stop] = gaps

    # Within a run of samples between gaps or caller breaks, frames are counted
    # from the intervals. After a gap or break, the count starts again from the
    # sample's time, so that clock drift doesn't build up over a long record,
    # but never before the end of the previous run.
    restart = gap_breaks if user_breaks is None else gap_breaks | user_breaks
    block_starts = np.r_[0, np.flatnonzero(restart) + 1]
    block_stops = np.r_[block_starts[1:], elapsed.size]
    end = 0
    for block_start, block_stop in zip(block_starts.tolist(), block_stops.tolist()):
        if kept is not None and block_start:
            # Leave room for the skipped rows when restarting from the clock.
            end += int(kept[block_start] - kept[block_start - 1]) - 1
        block = record_frames[block_start:block_stop]
        block[0] = max(int(np.floor(elapsed[block_start] * fs + 0.5 + _SLACK)), end)
        np.cumsum(block, out=block)
        end = int(block[-1]) + 1
    return record_frames, gap_breaks


def _sequence_frames(sequence, sequence_fs, fs, n_samples):
    """Return the frame of each sample from its sequence number."""
    if (
        isinstance(sequence_fs, bool)
        or not isinstance(sequence_fs, (int, float, np.integer, np.floating))
        or not np.isfinite(sequence_fs)
        or sequence_fs <= 0
    ):
        raise ValueError("sequence_fs must be a positive finite number")
    sequence = np.asarray(sequence)
    if sequence.shape != (n_samples,) or not np.issubdtype(sequence.dtype, np.integer):
        raise ValueError("sequence must have one integer for each sample")
    if int(sequence[-1]) - int(sequence[0]) > np.iinfo(np.int64).max:
        raise ValueError("The sequence spans too many ticks for a 64-bit offset")
    ticks = sequence.astype(np.int64) - np.int64(sequence[0])
    # Multiply before dividing. Rounding the rate ratio first can move an
    # exact half-frame just below the boundary or accumulate drift over time.
    _check_increasing(
        np.diff(ticks) * fs / sequence_fs, "sequence numbers", sequence=sequence
    )
    frames = np.floor(ticks * fs / sequence_fs + 0.5).astype(np.int64)
    same = np.flatnonzero(np.diff(frames) < 1)
    if same.size:
        index = int(same[0]) + 1
        raise ValueError(f"Samples {index - 1} and {index} are in the same frame")
    return frames


def _segment(
    samples,
    record_frames,
    fs,
    origin,
    first_time,
    as_datetime,
    reason,
    gap_frames=None,
    gap_seconds=None,
):
    samples = np.asarray(samples, dtype=np.int64)
    frame = int(record_frames[0])
    frames = np.asarray(record_frames, dtype=np.int64) - frame
    # The time of the segment's first frame on the record's timeline, which
    # can differ slightly from the first sample's own time.
    offset = first_time + frame / fs
    if as_datetime:
        if isinstance(origin, _Zoned):
            moment = origin.utc + datetime.timedelta(seconds=float(offset))
            start_time = moment.astimezone(origin.zone)
        else:
            start_time = origin + datetime.timedelta(seconds=float(offset))
    else:
        start_time = float(origin + offset)
    return TimedSegment(
        start=int(samples[0]),
        stop=int(samples[-1]) + 1,
        samples=samples,
        frame=frame,
        start_time=start_time,
        n_frames=int(frames[-1]) + 1,
        frames=frames,
        reason=reason,
        gap_frames=gap_frames,
        gap_seconds=gap_seconds,
    )


# Units of datetime64 and timedelta64 finer than a microsecond
_FINE_UNITS = ("ns", "ps", "fs", "as")


def _fine(array, kind):
    """Return datetime64 or timedelta64 times in a unit of a microsecond or less.

    Intervals are measured in the unit of the input, if it is finer, so that
    nanosecond times keep their precision. Start times are given as datetime
    objects, to the microsecond.
    """
    if array.dtype != object and np.datetime_data(array.dtype)[0] in _FINE_UNITS:
        return array
    return array.astype(f"{kind}[us]")


def _seconds(times):
    """Return an origin, the times in seconds after it, and the form of times."""
    array = np.asarray(times)
    if array.ndim != 1 or array.size == 0:
        raise ValueError("times must be a nonempty sequence")
    if array.dtype == object and all(
        isinstance(time, datetime.timedelta) for time in array
    ):
        array = array.astype("timedelta64[us]")
    if np.issubdtype(array.dtype, np.timedelta64):
        # Time differences, such as from a clock that starts at 0. NumPy treats
        # them as numbers, but a float cast would drop their unit.
        stamps = _fine(array, "timedelta64")
        if np.isnat(stamps).any():
            raise ValueError("times must not be missing")
        offsets = (stamps - stamps[0]) / np.timedelta64(1, "s")
        origin = stamps[0].astype("timedelta64[us]").astype(datetime.timedelta)
        return origin, offsets, True
    if np.issubdtype(array.dtype, np.datetime64) or array.dtype == object:
        zone = None
        if array.dtype == object:
            if not all(isinstance(time, datetime.datetime) for time in array):
                raise ValueError("times must be datetimes, time differences or numbers")
            aware = [time.tzinfo is not None for time in array]
            if any(aware) and not all(aware):
                raise ValueError("times must all have a time zone, or all have none")
            if all(aware):
                # Compare in UTC, and give start times in the zone of the first.
                zone = array[0].tzinfo
                array = np.array(
                    [
                        time.astimezone(datetime.UTC).replace(tzinfo=None)
                        for time in array
                    ]
                )
        stamps = _fine(array, "datetime64")
        if np.isnat(stamps).any():
            raise ValueError("times must not be missing")
        offsets = (stamps - stamps[0]) / np.timedelta64(1, "s")
        origin = stamps[0].astype("datetime64[us]").astype(datetime.datetime)
        if zone is not None:
            origin = _Zoned(origin.replace(tzinfo=datetime.UTC), zone)
        return origin, offsets, True
    if not np.issubdtype(array.dtype, np.number):
        raise ValueError("times must be datetimes, time differences or numbers")
    array = array.astype(np.float64, copy=False)
    if not np.isfinite(array).all():
        raise ValueError("times must be finite")
    return array[0], array - array[0], False


@dataclass(frozen=True)
class _Zoned:
    """The first time in UTC, and the time zone to give start times in."""

    utc: datetime.datetime
    zone: datetime.tzinfo


def _duration(value, name):
    if value is None:
        return None
    if isinstance(value, datetime.timedelta):
        value = value.total_seconds()
    elif isinstance(value, np.timedelta64):
        unit, step = np.datetime_data(value.dtype)
        if unit in ("Y", "M", "generic"):
            raise ValueError(f"{name} must be a duration with a fixed-length unit")
        if np.isnat(value):
            raise ValueError(f"{name} must not be missing")
        # Convert one tick, then scale with Python integers to avoid overflow.
        # Use milliseconds because NumPy's seconds-to-attoseconds ratio can overflow.
        count = int(value.view(np.int64)) * step
        tick = np.timedelta64(1, unit)
        ms = np.timedelta64(1, "ms")
        if tick >= ms:
            value = count * int(tick // ms) / 1000
        else:
            value = count / (1000 * int(ms // tick))
    if isinstance(value, bool) or not np.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be a non-negative duration")
    return float(value)
