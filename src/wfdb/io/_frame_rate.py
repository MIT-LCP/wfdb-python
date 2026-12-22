"""Choose a frame rate for signals with different sampling frequencies."""

import math
import numbers
import warnings
from fractions import Fraction

import numpy as np

__all__ = ["frame_rate"]

# A frame rate this many times slower than the slowest signal is valid, but
# usually means that one of the frequencies was rounded.
_SUSPICIOUS_SAMPLES_PER_FRAME = 8


def frame_rate(rates, *, strict=False):
    """Return the highest frame rate that suits every sampling frequency.

    In a WFDB record, each signal has a whole number of samples per frame, so
    every signal's sampling frequency must be a whole multiple of the record's
    frame rate. This returns the highest such frame rate: the greatest common
    divisor of the frequencies, which need not be whole numbers.

    Pass the result as ``fs``, and each signal's frequency as ``signal_fs``, to
    :class:`wfdb.SegmentedRecordWriter`.

    Parameters
    ----------
    rates : sequence of float
        The sampling frequency of each signal, in hertz.
    strict : bool, optional
        If the frame rate is so low that the slowest signal would have more
        than 8 samples per frame, raise an error instead of warning. This
        usually means that one of the frequencies was rounded: 500 and 256 Hz
        give a frame rate of 4 Hz, for example.

    Returns
    -------
    float
        The frame rate, in frames per second.

    Raises
    ------
    ValueError
        If no frequencies are given, or one is not a positive finite number,
        or, with `strict`, if the frame rate is suspiciously low.

    Examples
    --------
    >>> wfdb.frame_rate([500, 250, 125, 62.5])
    62.5
    >>> wfdb.frame_rate([500, 200])
    100.0

    """
    exact = [_exact(rate) for rate in rates]
    if not exact:
        raise ValueError("Give at least one sampling frequency")
    numerator = math.gcd(*(rate.numerator for rate in exact))
    denominator = math.lcm(*(rate.denominator for rate in exact))
    result = Fraction(numerator, denominator)

    slowest = min(exact)
    if slowest / result > _SUSPICIOUS_SAMPLES_PER_FRAME:
        counts = ", ".join(
            f"{float(rate):g} Hz: {rate / result}" for rate in dict.fromkeys(exact)
        )
        message = (
            f"The frame rate for these sampling frequencies is only "
            f"{float(result):g} Hz, giving samples per frame of {counts}. "
            "Check that none of the frequencies was rounded."
        )
        if strict:
            raise ValueError(message)
        warnings.warn(message, UserWarning, stacklevel=2)
    return float(result)


def _exact(rate):
    """Return a sampling frequency as a fraction."""
    if isinstance(rate, bool) or not isinstance(rate, numbers.Real):
        raise ValueError(f"Sampling frequencies must be numbers, not {rate!r}")
    if not math.isfinite(rate) or rate <= 0:
        raise ValueError(f"Sampling frequencies must be positive, not {rate!r}")
    if isinstance(rate, numbers.Rational):
        return Fraction(rate)
    # A float such as 1000 / 3 isn't exactly a fraction with a small
    # denominator, but is meant to be one. Take the simplest fraction that
    # rounds to the same value in the float's own precision, which is coarser
    # for a NumPy float32 than for a Python float.
    value = Fraction(float(rate))
    if isinstance(rate, np.floating):
        spacing = max(float(np.spacing(np.abs(rate))), math.ulp(float(rate)))
    else:
        spacing = math.ulp(float(rate))
    half = Fraction(spacing) / 2
    return _simplest_between(value - half, value + half)


def _simplest_between(low, high):
    """Return the fraction with the smallest denominator in [low, high]."""
    whole = math.floor(low)
    if whole == low:
        return Fraction(whole)
    if whole < math.floor(high):
        return Fraction(whole + 1)
    # Both ends have the same whole part: continue with the reciprocals of
    # their fractional parts, as in a continued fraction.
    return whole + 1 / _simplest_between(1 / (high - whole), 1 / (low - whole))
