"""Split timestamped samples into segments."""

from __future__ import annotations

import datetime
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class TimedSegment:
    """A run of samples that can be written as one segment.

    Attributes
    ----------
    start, stop : int
        The segment's samples are among ``times[start:stop]`` of the input.
    samples : ndarray
        Index of each of the segment's samples in the input. Samples left out
        because no channel is present are not included.
    start_time : datetime.datetime or float
        Time of the segment's first sample, in the form of the input times.
    n_frames : int
        Number of frames in the segment, including filled gaps.
    frames : ndarray
        Frame of each of the segment's samples, counted from the start of the
        segment.
    """

    start: int
    stop: int
    samples: np.ndarray
    start_time: datetime.datetime | float
    n_frames: int
    frames: np.ndarray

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
):
    """Split timestamped samples into segments.

    Data exported from monitoring systems often come as samples with
    timestamps, with gaps and changes in the signals that are recorded. This
    finds where each segment of a multi-segment record should start and end,
    so that each can be written with :class:`wfdb.SegmentedRecordWriter`.

    Frames are counted from the interval between each sample and the next.
    An interval of about one frame (from half a frame to one and a half
    frames) is the next frame, so clock drift does not build up within a
    segment. A longer interval leaves a gap in the segment, filled with
    missing samples, of the number of frames it rounds to. An interval longer
    than ``max_gap`` starts a new segment.

    Parameters
    ----------
    times : sequence of datetime.datetime, ndarray of datetime64, or ndarray
        Time of each sample, in increasing order. Numbers are in seconds.
        Datetimes can have a time zone, but must all have one or all have
        none. Times with a time zone are compared in UTC, and segment start
        times are given in the time zone of the first.
    fs : int or float
        Frame rate of the record, in frames per second.
    max_gap : datetime.timedelta or float, optional
        Longest gap to fill with missing samples. A longer gap starts a new
        segment. By default, every gap starts a new segment.
    max_duration : datetime.timedelta or float, optional
        Longest duration of a segment. A segment that would be longer is
        split into segments of at most this duration.
    channels_present : ndarray of bool, optional
        Which channels have a value for each sample, with one row per sample
        and one column per channel. A new segment starts wherever the set of
        channels changes. Samples without any channel are left out, as gaps.

    Returns
    -------
    list of TimedSegment
        The segments, in order.

    Raises
    ------
    ValueError
        If the times are not increasing, or two samples are less than half a
        frame apart.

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
    """
    if (
        isinstance(fs, bool)
        or not isinstance(fs, (int, float, np.integer, np.floating))
        or not np.isfinite(fs)
        or fs <= 0
    ):
        raise ValueError("fs must be a positive finite number")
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
    keep = np.ones(n_samples, dtype=bool)
    if channels_present is not None:
        present = np.asarray(channels_present, dtype=bool)
        if present.ndim != 2 or present.shape[0] != n_samples:
            raise ValueError(
                "channels_present must have one row per sample and one column "
                "per channel"
            )
        keep = present.any(axis=1)

    intervals = np.diff(seconds) * fs
    backwards = np.flatnonzero(intervals <= 0)
    if backwards.size:
        index = int(backwards[0]) + 1
        raise ValueError(
            f"The times must be increasing, but sample {index} is not after "
            f"sample {index - 1}"
        )
    close = np.flatnonzero(intervals < 0.5)
    if close.size:
        index = int(close[0]) + 1
        raise ValueError(
            f"Samples {index - 1} and {index} are less than half a frame apart"
        )

    kept = np.flatnonzero(keep)
    if kept.size == 0:
        return []
    # Frames from one kept sample to the next, and where a segment must end.
    intervals = np.diff(seconds[kept]) * fs
    steps = np.where(intervals > 1.5, np.floor(intervals + 0.5), 1).astype(np.int64)
    breaks = intervals > 1.5
    if max_gap is not None:
        gaps = np.diff(seconds[kept]) - 1 / fs
        breaks &= gaps > max_gap + 1e-9
    if present is not None:
        breaks |= np.any(present[kept[1:]] != present[kept[:-1]], axis=1)
    run_starts = np.r_[0, np.flatnonzero(breaks) + 1]
    run_stops = np.r_[run_starts[1:], kept.size]

    segments = []
    for run_start, run_stop in zip(run_starts.tolist(), run_stops.tolist()):
        frames = np.r_[0, np.cumsum(steps[run_start : run_stop - 1])]
        first = 0
        while first < frames.size:
            last = frames.size
            if max_frames is not None:
                last = int(
                    np.searchsorted(frames, frames[first] + max_frames, side="left")
                )
            segments.append(
                _segment(
                    kept[run_start + first : run_start + last],
                    frames[first:last] - frames[first],
                    origin,
                    seconds,
                    as_datetime,
                )
            )
            first = last
    return segments


def _segment(samples, frames, origin, seconds, as_datetime):
    samples = np.asarray(samples, dtype=np.int64)
    frames = np.asarray(frames, dtype=np.int64)
    start_time = seconds[samples[0]]
    if as_datetime:
        if isinstance(origin, _Zoned):
            moment = origin.utc + datetime.timedelta(seconds=float(start_time))
            start_time = moment.astimezone(origin.zone)
        else:
            start_time = origin + datetime.timedelta(seconds=float(start_time))
    else:
        start_time = float(origin + start_time)
    return TimedSegment(
        start=int(samples[0]),
        stop=int(samples[-1]) + 1,
        samples=samples,
        start_time=start_time,
        n_frames=int(frames[-1]) + 1,
        frames=frames,
    )


def _seconds(times):
    """Return an origin, the times in seconds after it, and the form of times."""
    array = np.asarray(times)
    if array.ndim != 1 or array.size == 0:
        raise ValueError("times must be a nonempty sequence")
    if np.issubdtype(array.dtype, np.datetime64) or array.dtype == object:
        zone = None
        if array.dtype == object:
            if not all(isinstance(time, datetime.datetime) for time in array):
                raise ValueError("times must be datetimes or numbers")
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
        stamps = array.astype("datetime64[us]")
        if np.isnat(stamps).any():
            raise ValueError("times must not be missing")
        offsets = (stamps - stamps[0]).astype(np.int64) / 1e6
        origin = stamps[0].astype(datetime.datetime)
        if zone is not None:
            origin = _Zoned(origin.replace(tzinfo=datetime.UTC), zone)
        return origin, offsets, True
    if not np.issubdtype(array.dtype, np.number):
        raise ValueError("times must be datetimes or numbers")
    array = array.astype(np.float64)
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
    if isinstance(value, bool) or not np.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be a non-negative duration")
    return float(value)
