"""The delay between the beats of two signals."""

from __future__ import annotations

import datetime
from dataclasses import dataclass, field

import numpy as np

from wfdb.processing._signal_quality import _require_int, _require_real

__all__ = ["SignalDelay", "signal_delay"]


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
        ``"too_few_beats"`` where the window holds fewer than ``min_beats``
        beats of the second signal, there are no reference beats, or fewer than
        ``min_beats`` beats match; ``"too_few_matched"`` where less than half of
        the beats that could match do, as when the two sets of beats are
        unrelated or many beats were missed or invented by a detector;
        ``"outside_range"`` where the delay that fits best lies outside
        ``delay_range``, or no pair of beats lies in it; and ``"ambiguous"``
        where another delay matches nearly as many beats, as with a very regular
        rhythm. The remedies differ: a longer window or a smaller ``min_beats``
        for ``"too_few_beats"``, checking the detections for
        ``"too_few_matched"``, a wider ``delay_range`` for ``"outside_range"``,
        and a narrower one, where the delay is known to lie in it, for
        ``"ambiguous"``.
    """

    times: np.ndarray
    delays: np.ndarray
    spreads: np.ndarray
    n_beats: np.ndarray
    reasons: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=object))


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
    window: float | datetime.timedelta | None = 300.0,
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
    window : float, datetime.timedelta, or None, optional
        Length of each window in seconds or as a ``timedelta``, or None for one
        window that holds the whole record.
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
    reference = _check_indices(reference_indices, "reference_indices")
    other = _check_indices(other_indices, "other_indices")
    fs = _require_real(fs, "fs", True)
    if isinstance(window, datetime.timedelta):
        window = window.total_seconds()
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
    if not other.size:
        numbers = np.zeros(0, dtype=int)
    elif window is None:
        numbers = np.zeros(1, dtype=int)
    else:
        # Windows are counted from sample 0. A shifted signal can have beats
        # before it, which get windows of their own.
        first = min(0, int((other[0] + _SLACK) // window_samples))
        numbers = np.arange(first, int((other[-1] + _SLACK) // window_samples) + 1)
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
