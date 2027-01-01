"""Pulse onset detection in arterial blood pressure (ABP) signals.

A port of ``wabp`` from the WFDB Software Package, written by Wei Zong
(Copyright (C) 1998-2010 Wei Zong). It is included in WFDB Python under the
MIT license with the permission of the author, given on 28 December 2026.

The algorithm is described in W. Zong, T. Heldt, G. B. Moody and R. G. Mark,
"An open-source algorithm to detect onset of arterial blood pressure pulses",
Computers in Cardiology 2003;30:259-262.
"""

import numpy as np
from numpy.typing import ArrayLike, NDArray

from wfdb.processing._signal_quality import _require_real

# Constants of wabp.c. Times are in seconds, the learning period in samples.
_EYE_CLOSING = 0.25
_LEARNING_SAMPLES = 1000
_SLOPE_WINDOW = 0.13
_QUIET_PERIOD = 2.5
_MIN_THRESHOLD_MMHG = 5
_INITIAL_AVERAGE = 8

# Used to digitize a physical signal when no ADC gain is given.
_DEFAULT_ADC_GAIN = 100.0


def _cdiv(numerator, denominator):
    """Divide integers as C does, rounding toward zero."""
    quotient = abs(numerator) // denominator
    return quotient if numerator >= 0 else -quotient


def _digitize(signal, adc_gain):
    """Return the signal in ADC units, holding the last value over gaps.

    The first sample must not be missing.
    """
    # Index of the latest valid sample at or before each position
    last = np.maximum.accumulate(
        np.where(np.isfinite(signal), np.arange(signal.size), 0)
    )
    return np.round(signal[last] * adc_gain).astype(np.int64)


def wabp_detect(
    signal: ArrayLike,
    fs: float,
    adc_gain: float | None = None,
) -> NDArray[np.int_]:
    """Detect pulse onsets in an arterial blood pressure signal.

    A port of WFDB's ``wabp``, which was designed for the blood pressure of
    adults and works best at 125 Hz.

    Parameters
    ----------
    signal : array_like
        One blood pressure signal in mmHg. Missing samples (NaN) take the
        last value before them. Those at the start of the signal are skipped,
        so that detection begins at the first sample present.
    fs : int, float
        Sampling frequency in Hz.
    adc_gain : float, optional
        ADC units per mmHg of the recording, such as the signal's ``adc_gain``.
        ``wabp`` works on ADC samples, so give this to get the onsets it
        finds, apart from the differences in the Notes. The default is 100.

    Returns
    -------
    onsets : ndarray
        Sample numbers of the pulse onsets.

    Notes
    -----
    As in ``wabp``, the detector first learns its threshold from the start of
    the signal. It finds no onsets in a signal shorter than 8 seconds, or
    than 1000 samples, which is longer than 8 seconds below 125 Hz.

    Unlike ``wabp -R``, this function does not resample the signal. ``wabp``
    works best at 125 Hz, so for another rate, resample the signal first with
    :func:`resample_sig` and map the onsets back through the locations it
    returns::

        resampled, locations = processing.resample_sig(signal, fs, 125)
        found = processing.wabp_detect(resampled, 125, adc_gain=adc_gain)
        onsets = np.round(locations[found]).astype(int)

    The onsets are those of ``wabp`` (WFDB 10.7.0), except that:

    - the minimum detection threshold is always 5 mmHg, where ``wabp`` adds
      the record's ADC baseline to it;
    - missing samples at the start of a signal are skipped, so they neither
      look like a pulse nor take up the learning period;
    - sampling frequencies above 512 Hz, where ``wabp`` stops with "slpsamp
      buffer too short", work;
    - if no pulse is found while learning, the quiet-period timer starts at
      0, where ``wabp`` leaves it unset.

    A reflected wave can make a second peak in each pulse almost as large as
    the first, especially with the subject upright, and ``wabp`` then finds an
    onset before each peak. In record 12726 of the Physiologic Response to
    Changes in Posture database, while the subject is tilted to 75 degrees,
    both ``wabp`` and this function find 1,805 onsets for 941 heartbeats. If
    an ECG is available, check the onsets against its beats, such as those of
    :func:`xqrs_detect`.

    Examples
    --------
    >>> import wfdb
    >>> from wfdb import processing
    >>> record = wfdb.read_record(
    ...     "sample-data/12726", layout="uniform", channel_names=["ABP"]
    ... )
    >>> abp = record.metadata.signals[0]
    >>> onsets = processing.wabp_detect(
    ...     record.signals.values[:, 0],
    ...     record.metadata.fs,
    ...     adc_gain=abp.adc_gain,
    ... )

    """
    signal = np.asarray(signal, dtype=np.float64)
    if signal.ndim != 1:
        raise ValueError("signal must be a 1d array")
    fs = _require_real(fs, "fs", True)
    if adc_gain is None:
        adc_gain = _DEFAULT_ADC_GAIN
    else:
        adc_gain = _require_real(adc_gain, "adc_gain", True)

    # wabp holds the sampling frequency in single precision
    sps = float(np.float32(fs))
    eye_closing = int(sps * _EYE_CLOSING)
    expect_period = int(sps * _QUIET_PERIOD)
    window = int(sps * _SLOPE_WINDOW)
    learning_end = int(_INITIAL_AVERAGE * fs + 0.5)

    present = np.flatnonzero(np.isfinite(signal))
    first = present[0] if present.size else signal.size
    x = _digitize(signal[first:], adc_gain)
    n = x.size
    # Below 1/16 Hz the initial average covers no samples
    if n == 0 or learning_end == 0:
        return np.zeros(0, dtype=int)

    # Slope sum: the rises between successive samples over the last window.
    # slope[t] covers the differences ending at samples t - window to t - 1,
    # and there are no rises after the end of the signal.
    pad = window + eye_closing + 2
    rises = np.zeros(n + pad + 1, dtype=np.int64)
    rises[2 : n + 1] = np.maximum(np.diff(x), 0)
    total = np.cumsum(rises)
    slope = total.copy()
    slope[window:] -= total[: total.size - window]
    slope = slope.tolist()

    # wabp stops once it has tried to read past the end of the record. Reading
    # the slope at a new time t reads sample t - 1.
    computed = 0
    ended = False

    def read(t):
        nonlocal computed, ended
        if t > computed:
            computed = t
            ended = t - 1 >= n
        return slope[t] if 0 <= t < len(slope) else 0

    threshold_floor = int(_MIN_THRESHOLD_MMHG * adc_gain + 0.5)
    initial = 0
    t = 0
    while t < learning_end and not ended:
        initial += read(t)
        t += 1
    t0 = initial // learning_end
    ta = 3 * t0
    t1 = 0

    onsets = []
    learning = True
    timer = 0
    t = 0
    while not ended:
        if learning:
            if t > _LEARNING_SAMPLES:
                learning = False
                t1 = t0
                t = 0
            else:
                t1 = 2 * t0

        if read(t) > t1:
            timer = 0
            high = low = read(t)
            for tt in range(t + 1, t + eye_closing // 2):
                high = max(high, read(tt))
            for tt in range(t - 1, t - eye_closing // 2, -1):
                low = min(low, read(tt))
            if high > low + 10:
                rise = high // 100 + 2
                onset = t - 5
                for tt in range(t, t - eye_closing // 2, -1):
                    if read(tt) - read(tt - 1) < rise:
                        onset = tt
                        break
                if not learning:
                    if onset >= n:
                        break
                    ended = False
                    onsets.append(max(onset, 0))
                ta += _cdiv(high - ta, 10)
                t1 = _cdiv(ta, 3)
                t += eye_closing
        elif not learning:
            timer += 1
            if timer > expect_period and ta > threshold_floor:
                ta -= 1
                t1 = _cdiv(ta, 3)
        t += 1

    return np.array(onsets, dtype=int) + first
