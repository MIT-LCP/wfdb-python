"""The delay between the beats of two signals."""

from __future__ import annotations

import datetime
from dataclasses import dataclass
from typing import Literal

import numpy as np

from wfdb._time import timedelta64_seconds
from wfdb.io.annotation import Annotation
from wfdb.io.signal_values import ExpandedSignals, RecordData
from wfdb.processing._abp import wabp_detect
from wfdb.processing._average_beats import _selected
from wfdb.processing._signal_quality import (
    _require_int,
    _require_real,
    _resolve_channel_keys,
)
from wfdb.processing.qrs import xqrs_detect

__all__ = ["SignalDelay", "signal_delay", "signal_delay_record"]


@dataclass(frozen=True, eq=False, slots=True)
class SignalDelay:
    """The delay between the beats of two signals, window by window.

    Attributes
    ----------
    times : ndarray of float
        Start of each window, in seconds from sample 0.
    delays : ndarray of float
        Median delay of the matched beats, in seconds, positive when the second
        signal is later than the reference. ``NaN`` where the beats do not
        show a single delay.
    spreads : ndarray of float
        Interquartile range of the delays of the matched beats, in seconds, or
        ``NaN`` where ``delays`` is.
    n_beats : ndarray of int
        Number of beats matched with one of the other signal, or 0 where
        ``delays`` is ``NaN``.
    reasons : ndarray of str
        Why no delay is reported in each window, or ``""`` where one is:
        ``"too_few_beats"`` where the window holds too few beats, or too few
        match, ``"too_few_matched"`` where less than half of the beats that
        could match do, ``"outside_range"`` where the delay that fits best
        lies outside ``delay_range``, and ``"ambiguous"`` where another delay
        matches nearly as many beats.
    """

    times: np.ndarray
    delays: np.ndarray
    spreads: np.ndarray
    n_beats: np.ndarray
    reasons: np.ndarray


def _check_indices(indices, name):
    indices = np.asarray(indices)
    if indices.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")
    if indices.size and not np.all(np.isfinite(indices)):
        raise ValueError(f"{name} must be finite")
    # Sorted, with a beat that is listed twice kept once
    return np.unique(indices.astype(float))


# Rounding slack, in samples, for limits given in seconds: 0.29 s at 100 Hz is
# 28.999999999999996 samples.
_SLACK = 1e-6


def _window_delay(reference, other, delay_range, tolerance, min_beats):
    """Return the delay, spread and number of pairs for one window.

    Where no delay is reported, the first three results are ``None`` and the
    fourth says why, as in `SignalDelay.reasons`. The arguments and results
    are in samples, so that the differences between beats are exact.
    """
    low, high = delay_range[0] - _SLACK, delay_range[1] + _SLACK
    width = 2 * tolerance + _SLACK
    # Every difference between a beat of `other` and a reference beat that is in
    # the range, or close enough to it to be matched with one that is
    first = np.searchsorted(reference, other - high - width, side="left")
    last = np.searchsorted(reference, other - low + width, side="right")
    lengths = last - first
    other_beat = np.repeat(np.arange(other.size), lengths)
    if not other_beat.size:
        if not reference.size:
            return None, None, None, "too_few_beats"
        return None, None, None, "outside_range"
    # Expand the ranges [first, last) without a separate array per beat.
    # Each range ends at cumsum(lengths) in the flat array and at last in
    # the reference, so their difference shifts every index in that range.
    offsets = last - np.cumsum(lengths)
    reference_beat = np.arange(other_beat.size) + offsets[other_beat]
    differences = other[other_beat] - reference[reference_beat]
    order = np.argsort(differences, kind="stable")
    differences = differences[order]

    # The number and the median of the differences in the interval that starts
    # at each one
    starts = np.arange(differences.size)
    ends = np.searchsorted(differences, differences + width, side="right")
    counts = ends - starts
    medians = (
        differences[starts + (counts - 1) // 2] + differences[starts + counts // 2]
    ) / 2
    inside = (medians >= low) & (medians <= high)
    # The fullest interval, taking one in the range if another is as full
    best = int(np.argmax(counts + 0.5 * inside))
    if not inside[best]:
        return None, None, None, "outside_range"
    # A beat is counted once, even if the tolerance lets it match two
    pairs = order[best : ends[best]]
    count = min(
        np.unique(other_beat[pairs]).size, np.unique(reference_beat[pairs]).size
    )

    # Reference beats that could have a partner among these beats
    delay = differences[best]
    left = reference.searchsorted(other[0] - delay - width)
    right = reference.searchsorted(other[-1] - delay + width, side="right")
    n_reference = right - left
    if count < min_beats:
        return None, None, None, "too_few_beats"
    if count < 0.5 * max(n_reference, other.size):
        return None, None, None, "too_few_matched"
    # A second delay that fits nearly as well means that the beats cannot tell
    # them apart, as with a very regular rhythm
    apart = inside & (np.abs(differences - differences[best]) > width)
    nearly = counts[best] - max(1, 0.1 * counts[best])
    if np.any(counts[apart] >= nearly):
        return None, None, None, "ambiguous"

    matched = differences[best : ends[best]]
    lower, median, upper = np.percentile(matched, [25, 50, 75])
    return median, upper - lower, count, ""


def signal_delay(
    reference_indices,
    other_indices,
    fs: float,
    *,
    window: float | datetime.timedelta | np.timedelta64 | None = 300.0,
    delay_range: tuple[float, float] = (-10.0, 10.0),
    tolerance: float = 0.05,
    min_beats: int = 10,
) -> SignalDelay:
    """Measure the delay between the beats detected in two signals.

    Signals that were recorded by different devices can be shifted against each
    other, by a fixed or a changing amount. In each window, this function finds
    the delay that brings the most beats of the second signal to within
    ``tolerance`` of a reference beat. The variation of the intervals between
    beats is what tells one delay from another, so it also works for delays
    longer than a beat.

    Parameters
    ----------
    reference_indices : array_like
        Sample numbers of the beats of the reference signal, such as the QRS
        complexes of an ECG.
    other_indices : array_like
        Sample numbers of the same beats in the other signal, such as the
        pulses of a blood pressure or a plethysmogram.
    fs : float
        Sampling frequency of the sample numbers, in Hz. Both sets of beats
        must be numbered at this frequency.
    window : float, datetime.timedelta, numpy.timedelta64, or None, optional
        Length of each window in seconds or as a time difference. NumPy time
        differences must have a fixed-length unit. Use None for one window
        that holds the whole record.
    delay_range : tuple of float, optional
        Shortest and longest delay to look for, in seconds. A negative delay
        means that the other signal is earlier than the reference. A narrower
        range, such as ``(0, 0.6)``, can settle the delay of a rhythm too
        regular to tell apart over a wide one.
    tolerance : float, optional
        Largest difference, in seconds, from the delay at which two beats are
        still matched. It should be much shorter than the time between beats.
    min_beats : int, optional
        Fewest matched pairs from which a delay is reported.

    Returns
    -------
    SignalDelay
        The delay, its spread and the number of matched beats in each window.
        The delay is ``NaN`` where fewer than ``min_beats`` or less than half of
        the beats match, where another delay matches nearly as many, and where
        the delay lies outside ``delay_range``. ``reasons`` says which of
        these happened in each window.

    Notes
    -----
    A delay between an ECG and a pulse includes the time that the pulse takes
    to arrive, typically a few tenths of a second.

    A fairly regular rhythm fits several delays, one beat apart, so the default
    ``delay_range`` often gives ``NaN`` for it. With the default ``tolerance``
    this happens when the intervals between beats vary by about 3% or less.
    Where the delay is known to be shorter than a beat, narrow the range, for
    example to ``(0, 0.6)``. Only do so when the delay is known to lie in the
    range: if it does not, the beats can match the wrong neighbors and give a
    wrong delay instead of ``NaN``.

    The other ``reasons`` for a ``NaN`` call for different remedies: a longer
    window or a smaller ``min_beats`` for ``"too_few_beats"``, checking the
    detections for missed or invented beats for ``"too_few_matched"``, and a
    wider ``delay_range`` for ``"outside_range"``.

    Examples
    --------
    >>> import numpy as np
    >>> import wfdb.processing
    >>> intervals = np.random.default_rng(0).integers(70, 110, 100)
    >>> beats = np.cumsum(intervals)
    >>> result = wfdb.processing.signal_delay(beats, beats + 25, fs=100)
    >>> result.delays
    array([0.25])

    """
    return _signal_delay(
        reference_indices, other_indices, fs, window, delay_range, tolerance, min_beats
    )


def _signal_delay(
    reference_indices,
    other_indices,
    fs,
    window,
    delay_range,
    tolerance,
    min_beats,
    length=None,
):
    """Measure the delay in the windows of `length` samples, or up to the last beat."""
    reference = _check_indices(reference_indices, "reference_indices")
    other = _check_indices(other_indices, "other_indices")
    fs = _require_real(fs, "fs", True)
    if isinstance(window, datetime.timedelta):
        window = window.total_seconds()
    elif isinstance(window, np.timedelta64):
        window = timedelta64_seconds(window, "window")
    if window is not None:
        window = _require_real(window, "window", True)
    low, high = (_require_real(value, "delay_range") for value in delay_range)
    if not low < high:
        raise ValueError(f"delay_range must be in increasing order: {delay_range!r}")
    delay_range = (low, high)
    tolerance = _require_real(tolerance, "tolerance", True)
    min_beats = _require_int(min_beats, "min_beats", 1)

    delay_range = (low * fs, high * fs)
    tolerance = tolerance * fs
    if window is not None:
        window_samples = window * fs
    if not other.size and length is None:
        numbers = np.zeros(0, dtype=int)
    elif window is None:
        numbers = np.zeros(1, dtype=int)
    else:
        # Windows are counted from sample 0. A shifted signal can have beats
        # before it, which get windows of their own.
        if length is None:
            first, last = other[[0, -1]] + _SLACK
        else:
            # A beat can lie between the start of the last frame and its end
            first, last = 0, length - _SLACK
        first = min(0, int(first // window_samples))
        numbers = np.arange(first, int(last // window_samples) + 1)
    delays = np.full(numbers.size, np.nan)
    spreads = np.full(numbers.size, np.nan)
    n_beats = np.zeros(numbers.size, dtype=int)
    reasons = np.full(numbers.size, "", dtype=object)

    for position, number in enumerate(numbers):
        beats = other
        if window is not None:
            edges = (np.array([number, number + 1]) * window_samples) - _SLACK
            start, stop = other.searchsorted(edges)
            beats = other[start:stop]
        if beats.size < min_beats:
            reasons[position] = "too_few_beats"
            continue
        delay, spread, count, reason = _window_delay(
            reference, beats, delay_range, tolerance, min_beats
        )
        reasons[position] = reason
        if delay is not None:
            n_beats[position] = count
            delays[position], spreads[position] = delay / fs, spread / fs

    times = numbers * (window or 0.0)
    return SignalDelay(times.astype(float), delays, spreads, n_beats, reasons)


# The sampling frequency for which wabp was designed, in Hz
_PULSE_FS = 125
# The pulse size to scale to, in mmHg, and the fastest change to keep, in mmHg/s
_PULSE_SIZE = 50
_SIZE_PERCENTILE = 75
_LARGEST_STEP = 4000


def _resample_pulses(values, fs):
    """Return the values at 125 Hz, and the position of each in samples of `values`.

    Unlike a Fourier method, this does not spread a sudden change over the signal.
    """
    # Missing samples take the last value before them, as in wabp_detect
    present = np.flatnonzero(np.isfinite(values))
    if not present.size:
        return np.zeros(len(values)), np.arange(len(values))
    last = np.searchsorted(present, np.arange(len(values)), side="right") - 1
    values = values[present[np.maximum(last, 0)]]
    # Average as many samples as fit in a new one, to reduce noise
    width = min(max(int(fs / _PULSE_FS), 1), len(values))
    values = np.lib.stride_tricks.sliding_window_view(values, width).mean(axis=1)
    count = int((len(values) - 1) * _PULSE_FS / fs) + 1
    positions = np.arange(count) * (fs / _PULSE_FS)
    resampled = np.interp(positions, np.arange(len(values)), values)
    return resampled, positions + (width - 1) / 2


def _pulse_size(values):
    """Return the usual size of the pulses in a signal, or 0 if it has none."""
    # The range in 2 s has at least one pulse, and little of any slow change
    length = 2 * _PULSE_FS
    parts = (values[start : start + length] for start in range(0, len(values), length))
    # The percentiles leave out an artifact of a few samples
    ranges = (np.percentile(part, [5, 95]) for part in parts)
    sizes = [high - low for low, high in ranges if high > low]
    # More than the median, because the sensor can be off for half of the signal
    return np.percentile(sizes, _SIZE_PERCENTILE) if sizes else 0


def _pulse_onsets(values, fs, units):
    """Return the pulse onsets of a blood pressure or another pulse signal."""
    values, positions = _resample_pulses(values, fs)
    scale = 1
    if units is None or units.casefold() != "mmhg":
        size = _pulse_size(values)
        if not size:
            return np.zeros(0)
        scale = _PULSE_SIZE / size
    # wabp follows the steps between samples, so the level does not matter, but
    # it can miss the pulses for minutes after one very large step
    limit = _LARGEST_STEP / _PULSE_FS
    steps = np.diff(values, prepend=values[:1]) * scale
    levels = steps.clip(-limit, limit).cumsum()
    return positions[wabp_detect(levels, _PULSE_FS)]


def _record_beats(record, source, signal_type, name):
    """Return the beats of a signal or an annotation, in frames of the record."""
    if signal_type not in ("ecg", "pulse"):
        raise ValueError(f"{name}_type must be 'ecg' or 'pulse', got {signal_type!r}")
    fs = record.metadata.fs
    if isinstance(source, Annotation):
        frames = np.asarray(source.sample)[_selected(source, None)]
        if source.fs is not None:
            frames = frames * fs / _require_real(source.fs, f"{name}.fs", True)
        return frames[(frames >= 0) & (frames < record.metadata.n_frames)]
    if not isinstance(source, str):
        raise TypeError(
            f"{name} must be the name of a signal or an Annotation, "
            f"got {type(source).__name__}"
        )
    keys = _resolve_channel_keys([signal.name for signal in record.metadata.signals])
    if source not in keys:
        raise ValueError(f"record has no signal {source!r}, only {', '.join(keys)}")
    channel = keys.index(source)
    if isinstance(record.signals, ExpandedSignals):
        values = record.signals.values[channel]
        samples_per_frame = record.signals.samples_per_frame[channel]
    else:
        values = record.signals.values[:, channel]
        samples_per_frame = 1
    fs = fs * samples_per_frame
    if signal_type == "ecg":
        beats = xqrs_detect(values, fs, verbose=False)
    else:
        beats = _pulse_onsets(values, fs, record.metadata.signals[channel].units)
    return np.asarray(beats) / samples_per_frame


def signal_delay_record(
    record: RecordData,
    reference: str | Annotation,
    other: str | Annotation,
    *,
    reference_type: Literal["ecg", "pulse"] = "ecg",
    other_type: Literal["ecg", "pulse"] = "pulse",
    window: float | datetime.timedelta | np.timedelta64 | None = 300.0,
    delay_range: tuple[float, float] = (-10.0, 10.0),
    tolerance: float = 0.05,
    min_beats: int = 10,
) -> SignalDelay:
    """Measure the delay between the beats of two signals of a record.

    This detects the beats of each signal and passes them to
    :func:`signal_delay`, which explains how the delay is found.

    Parameters
    ----------
    record : RecordData
        Record from :func:`wfdb.read_record`. If a signal has several samples
        per frame, read the record with ``layout="expanded"``. The uniform
        layout averages them, which makes the delay less accurate.
    reference, other : str or Annotation
        Name of the signal in the record, or its beats from
        :func:`wfdb.read_annotations`, with sample numbers relative to the
        start of ``record``. For a record that was read from a later time,
        read them from the same time with ``relative_samples=True``. Their
        ``start`` is in samples of the annotation file, which can have another
        sampling frequency. If their ``fs`` is None, they are taken to be at
        the sampling frequency of ``record``. Annotations that are not beats,
        or are outside ``record``, are ignored.
    reference_type, other_type : {"ecg", "pulse"}, optional
        How to detect the beats of each signal: the QRS complexes of an
        ``"ecg"``, or the pulse onsets of a ``"pulse"`` signal, such as a blood
        pressure or a plethysmogram. Not used for an annotation.
    window, delay_range, tolerance, min_beats : optional
        As for :func:`signal_delay`.

    Returns
    -------
    SignalDelay
        The delay, its spread and the number of matched beats in each window,
        and why no delay is reported where there is none. There is a result for
        every window of the record, even where ``other`` has no beats.

    Raises
    ------
    TypeError
        If ``record`` is not a ``RecordData``, or ``reference`` or ``other`` is
        not a name or an ``Annotation``.
    ValueError
        If the record has no signal with that name or is too short for beat
        detection, or an option is invalid.

    Notes
    -----
    The beats of an ECG are found with :func:`xqrs_detect`, and pulses with
    :func:`wabp_detect`, after resampling the signal to 125 Hz. A pulse signal
    whose units are not mmHg is also scaled to the pulse size of a blood
    pressure. To use another detector, pass its beats to :func:`signal_delay`.
    A large artifact in an ECG can keep :func:`xqrs_detect` from finding the
    beats after it, and the windows after it then have no delay.

    Each pulse must be a rise of the signal. The raw light level of an optical
    sensor falls with each pulse, so it must be inverted first.

    The heart rhythm is often so regular that several delays fit, one beat
    apart, and ``reasons`` is then ``"ambiguous"``. See the Notes of
    :func:`signal_delay` for when ``delay_range`` can be narrowed.

    Examples
    --------
    >>> import wfdb
    >>> from wfdb.processing import signal_delay_record
    >>> record = wfdb.read_record("sample-data/12726", layout="uniform")

    The same device recorded both signals, so the delay is less than 1 second:

    >>> result = signal_delay_record(
    ...     record, "ECG", "ABP", window=None, delay_range=(0, 1)
    ... )
    >>> result.delays.round(1)
    array([0.2])

    """
    if not isinstance(record, RecordData):
        raise TypeError(
            f"record must be a RecordData from read_record, got {type(record).__name__}"
        )
    fs = _require_real(record.metadata.fs, "fs", True)
    if record.signals.kind == "digital":
        record = record.to_physical()
    return _signal_delay(
        _record_beats(record, reference, reference_type, "reference"),
        _record_beats(record, other, other_type, "other"),
        fs,
        window,
        delay_range,
        tolerance,
        min_beats,
        record.metadata.n_frames,
    )
