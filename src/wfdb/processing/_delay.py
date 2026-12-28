"""The delay between the beats of two signals."""

from __future__ import annotations

import datetime
from dataclasses import dataclass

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
        Number of matched pairs of beats, or 0 where ``delays`` is ``NaN``.
    """

    times: np.ndarray
    delays: np.ndarray
    spreads: np.ndarray
    n_beats: np.ndarray


def _check_indices(indices, name):
    indices = np.asarray(indices)
    if indices.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional")
    if indices.size and not np.all(np.isfinite(indices)):
        raise ValueError(f"{name} must be finite")
    return np.sort(indices.astype(float))


# Rounding slack, in samples, for limits given in seconds: 0.29 s at 100 Hz is
# 28.999999999999996 samples.
_SLACK = 1e-6


def _window_delay(reference, other, delay_range, tolerance, min_beats):
    """Return the delay, spread and number of pairs for one window, or None.

    The arguments and results are in samples, so that the differences between
    beats are exact.
    """
    low, high = delay_range[0] - _SLACK, delay_range[1] + _SLACK
    width = 2 * tolerance + _SLACK
    # Every difference between a beat of `other` and a reference beat that is
    # close enough before or after it
    first = np.searchsorted(reference, other - high, side="left")
    last = np.searchsorted(reference, other - low, side="right")
    differences = np.sort(
        np.concatenate(
            [b - reference[i:j] for b, i, j in zip(other, first, last, strict=True)]
        )
    )
    if not differences.size:
        return None

    # The number of differences in the interval that starts at each one. With a
    # tolerance much shorter than a beat, a beat is counted once.
    ends = np.searchsorted(differences, differences + width, side="right")
    counts = ends - np.arange(differences.size)
    best = int(np.argmax(counts))
    count = int(counts[best])

    # Reference beats that could have a partner among these beats
    delay = differences[best]
    n_reference = np.count_nonzero(
        (reference >= other[0] - delay - width)
        & (reference <= other[-1] - delay + width)
    )
    if count < min_beats or count < 0.5 * max(n_reference, other.size):
        return None
    # A second delay that fits nearly as well means that the beats cannot tell
    # them apart, as with a very regular rhythm
    apart = np.abs(differences - differences[best]) > width
    if np.any(counts[apart] > 0.9 * count):
        return None

    matched = differences[best : ends[best]]
    lower, median, upper = np.percentile(matched, [25, 50, 75])
    return median, upper - lower, count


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
        The delay, its spread and the number of matched pairs in each window.
        The delay is ``NaN`` where fewer than ``min_beats`` pairs or less than
        half of the beats match, and where another delay matches nearly as many.

    Notes
    -----
    A delay between an ECG and a pulse includes the time that the pulse takes
    to arrive, typically a few tenths of a second.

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
        numbers = np.arange(int((other[-1] + _SLACK) // window_samples) + 1)
    delays = np.full(numbers.size, np.nan)
    spreads = np.full(numbers.size, np.nan)
    n_beats = np.zeros(numbers.size, dtype=int)

    for position, number in enumerate(numbers):
        beats = other
        if window is not None:
            edges = (np.array([number, number + 1]) * window_samples) - _SLACK
            beats = other[(other >= edges[0]) & (other < edges[1])]
        if not beats.size:
            continue
        found = _window_delay(reference, beats, delay_range, tolerance, min_beats)
        if found is not None:
            delay, spread, n_beats[position] = found
            delays[position], spreads[position] = delay / fs, spread / fs

    times = numbers * (window or 0.0)
    return SignalDelay(times.astype(float), delays, spreads, n_beats)
