import operator
from itertools import chain

import numpy as np
import pandas as pd
from scipy.ndimage import median_filter

from wfdb.processing._api_aliases import keyword_alias
from wfdb.processing.basic import smooth


@keyword_alias("sig", "signal")
def find_peaks(sig):
    r"""Find hard peaks and soft peaks in a signal, defined as follows:

    - Hard peak: a peak that is either /\ or \/.
    - Soft peak: a peak that is either /-*\ or \-*/.
      In this case we define the middle as the peak.

    Equal neighboring samples, including infinities of the same sign, form
    a flat section. A peak cannot span a missing sample (NaN).

    Parameters
    ----------
    signal : np array
        The 1d signal array. ``sig`` remains an alias.

    Returns
    -------
    hard_peaks : ndarray
        Array containing the indices of the hard peaks.
    soft_peaks : ndarray
        Array containing the indices of the soft peaks.

    """
    if len(sig) == 0:
        return np.empty([0]), np.empty([0])

    sig = np.asarray(sig)
    # NaNs compare unequal to themselves, even in object arrays. Ordering
    # them in an object array can raise on Windows, so use a placeholder
    # for the comparisons and mark the affected slopes as missing below.
    missing = np.not_equal(sig, sig)
    has_missing = missing.any()
    if has_missing and sig.dtype.kind == "O":
        sig = np.where(missing, 0, sig)

    # Compare neighbors to avoid integer overflow and inf - inf on flat sections.
    left, right = sig[:-1], sig[1:]
    slopes = np.subtract(right > left, right < left, dtype=np.int8)
    if has_missing:
        slopes = np.where(missing[:-1] | missing[1:], np.nan, slopes)

    slope_changes = np.diff(slopes)
    hard_peaks = np.flatnonzero(np.abs(slope_changes) == 2) + 1

    # A flat top or bottom is entered and left by two changes of slope with the
    # same sign, with no other change between them. The peak is the midpoint.
    # Keep NaNs between changes so we never pair slopes across a gap.
    changes = np.flatnonzero(slope_changes != 0)
    values = slope_changes[changes]
    flat = np.flatnonzero((np.abs(values[:-1]) == 1) & (values[:-1] == values[1:]))
    soft_peaks = (changes[flat] + changes[flat + 1]) // 2 + 1

    return hard_peaks, soft_peaks


@keyword_alias("sig", "signal")
def find_local_peaks(sig, radius):
    """Find all local peaks in a signal.

    A sample is a local peak if it is the largest value within the <radius> samples on
    its left and right. In cases where it shares the max value with nearby samples, the
    first of these samples is classified as the local peak. The search then continues
    <radius> samples later, so a flat top that is wider than <radius> samples gives a
    peak every <radius> samples along it.

    Parameters
    ----------
    signal : ndarray
        1d numpy array of the signal. ``sig`` remains an alias.
    radius : int
        The radius in which to search for defining local maxima.

    Returns
    -------
    ndarray
        The locations of all local peaks. An empty signal returns an empty array.

    """
    from scipy.ndimage import maximum_filter1d

    # TODO: Fix flat mountain scenarios.
    sig = np.asarray(sig)
    if sig.size == 0:
        return np.empty(0)

    min_value, max_value = np.min(sig), np.max(sig)
    if min_value == max_value:
        return np.empty(0)

    # Use Python integers for window bounds, even for unsigned NumPy radii.
    # A wider radius cannot include more samples or select a second peak.
    radius = min(operator.index(radius), len(sig))

    # maximum_filter1d uses doubles internally, losing small differences in
    # 64-bit integers outside the exact integer range of a double.
    if sig.dtype.kind in "iu" and (
        int(min_value) < -(1 << 53) or int(max_value) > (1 << 53)
    ):
        return _scan_local_peaks(sig, radius)

    # The search continues at least one sample later
    step = max(radius, 1)
    # maximum_filter1d supports booleans, integers, float32 and float64.
    # float16 values are all exactly float32 values. Other types (such as
    # complex numbers) are checked one sample at a time.
    if sig.dtype.type is np.float16:
        sig = sig.astype(np.float32)
    elif sig.dtype.kind not in "biu" and sig.dtype.type not in (np.float32, np.float64):
        return _scan_local_peaks(sig, radius)

    n = len(sig)
    size = 2 * radius + 1
    peak_inds = []
    next_allowed = 0
    # Work on blocks of the signal, so that the arrays below stay small
    for start in range(0, n, _PEAK_BLOCK_SIZE):
        stop = min(start + _PEAK_BLOCK_SIZE, n)
        # The block with the `radius` samples on each side
        lo = max(0, start - radius)
        hi = min(n, stop + radius)
        seg = sig[lo:hi]
        seg_nan = np.isnan(seg) if sig.dtype.kind == "f" else None
        has_nan = seg_nan is not None and seg_nan.any()

        # The largest value within `radius` samples of each sample. A NaN
        # can spoil the result of maximum_filter1d well beyond its own
        # window, so filter a copy with -inf in its place.
        window_max = maximum_filter1d(
            np.where(seg_nan, -np.inf, seg) if has_nan else seg,
            size=size,
            mode="nearest",
        )[start - lo : stop - lo]
        is_candidate = sig[start:stop] == window_max
        if has_nan:
            # A window that contains NaN has no peak
            nan_nearby = maximum_filter1d(seg_nan.view(np.uint8), size, mode="nearest")
            is_candidate &= nan_nearby[start - lo : stop - lo] == 0

        # Take the candidates in order, skipping any within `radius` samples
        # after the previous peak. Within a run of consecutive candidates
        # (such as a flat top), that is every `radius` samples.
        edges = np.flatnonzero(np.diff(is_candidate.view(np.int8), prepend=0, append=0))
        for run_start, run_stop in zip(edges[0::2].tolist(), edges[1::2].tolist()):
            first = max(start + run_start, next_allowed)
            if first < start + run_stop:
                run_peaks = range(first, start + run_stop, step)
                peak_inds.extend(run_peaks)
                next_allowed = run_peaks[-1] + step

    return np.array(peak_inds)


# The number of samples that find_local_peaks and shift_peaks process at a time
_PEAK_BLOCK_SIZE = 65536


def _scan_local_peaks(sig, radius):
    """Find local peaks by checking one sample at a time.

    This is used by `find_local_peaks` for signal types that
    scipy.ndimage.maximum_filter1d does not support.

    """
    step = max(radius, 1)
    peak_inds = []
    i = 0
    while i < len(sig):
        if sig[i] == sig[max(0, i - radius) : i + radius + 1].max():
            peak_inds.append(i)
            i += step
        else:
            i += 1
    return np.array(peak_inds)


@keyword_alias("sig", "signal")
@keyword_alias("peak_inds", "peak_indices")
def correct_peaks(
    sig, peak_inds, search_radius, smooth_window_size, peak_dir="compare"
):
    """Adjust a set of detected peaks to coincide with local signal maxima.

    Parameters
    ----------
    signal : ndarray
        The 1d signal array. Missing samples (NaN) are skipped. ``sig``
        remains an alias.
    peak_indices : np array
        Array of the original peak indices. ``peak_inds`` remains an alias.
    search_radius : int
        The radius within which the original peaks may be shifted. A peak
        with only missing samples in this radius is not shifted.
    smooth_window_size : int
        The window size of the moving average filter applied on the
        signal. Peak distance is calculated on the difference between
        the original and smoothed signal.
    peak_dir : str, optional
        The expected peak direction: 'up' or 'down', 'both', or
        'compare'.

        - If 'up', the peaks will be shifted to local maxima.
        - If 'down', the peaks will be shifted to local minima.
        - If 'both', the peaks will be shifted to local maxima of the
          rectified signal.
        - If 'compare', the function will try both 'up' and 'down'
          options, and choose the direction that gives the largest mean
          distance from the smoothed signal.

    Returns
    -------
    shifted_peak_inds : ndarray
        Array of the corrected peak indices.

    """
    sig_len = sig.shape[0]
    n_peaks = len(peak_inds)

    # A NaN would spread to all smoothed samples within half a window, so draw a
    # line across missing samples first
    filled = sig
    if np.isnan(sig).any():
        filled = pd.Series(sig).interpolate(limit_direction="both").values

    # Subtract the smoothed signal from the original. Near the ends, average only
    # the samples inside the signal, so that an offset does not look like a peak.
    inside = smooth(sig=np.ones(sig_len), window_size=smooth_window_size)
    sig = sig - smooth(sig=filled, window_size=smooth_window_size) / inside

    # Shift peaks to local maxima
    if peak_dir == "up":
        shifted_peak_inds = shift_peaks(
            sig=sig,
            peak_inds=peak_inds,
            search_radius=search_radius,
            peak_up=True,
        )
    elif peak_dir == "down":
        shifted_peak_inds = shift_peaks(
            sig=sig,
            peak_inds=peak_inds,
            search_radius=search_radius,
            peak_up=False,
        )
    elif peak_dir == "both":
        shifted_peak_inds = shift_peaks(
            sig=np.abs(sig),
            peak_inds=peak_inds,
            search_radius=search_radius,
            peak_up=True,
        )
    else:
        shifted_peak_inds_up = shift_peaks(
            sig=sig,
            peak_inds=peak_inds,
            search_radius=search_radius,
            peak_up=True,
        )
        shifted_peak_inds_down = shift_peaks(
            sig=sig,
            peak_inds=peak_inds,
            search_radius=search_radius,
            peak_up=False,
        )

        # Choose the direction with the biggest deviation. Peaks left on a missing
        # sample are the same in both directions, so the sums compare like the means.
        up_dist = np.nansum(np.abs(sig[shifted_peak_inds_up]))
        down_dist = np.nansum(np.abs(sig[shifted_peak_inds_down]))

        if up_dist >= down_dist:
            shifted_peak_inds = shifted_peak_inds_up
        else:
            shifted_peak_inds = shifted_peak_inds_down

    return shifted_peak_inds


@keyword_alias("sig", "signal")
@keyword_alias("peak_inds", "peak_indices")
def shift_peaks(sig, peak_inds, search_radius, peak_up):
    """Helper function for correct_peaks.

    Return the shifted peaks to local maxima or minima within a radius.

    Parameters
    ----------
    signal : ndarray
        The 1d signal array. Missing samples (NaN) are skipped. ``sig``
        remains an alias.
    peak_indices : np array
        Array of the original peak indices. ``peak_inds`` remains an alias.
    search_radius : int
        The radius within which the original peaks may be shifted. A peak
        with only missing samples in this radius is not shifted.
    peak_up : bool
        Whether the expected peak direction is up.

    Returns
    -------
    shifted_peak_inds : ndarray
        Array of the corrected peak indices.

    """
    # Valid sample indices fit in np.intp. Widen before window arithmetic:
    # unsigned subtraction wraps near zero, narrow integers can wrap at the
    # right edge, and uint64 plus signed shifts can otherwise become float64.
    peak_inds = np.asarray(peak_inds)
    if peak_inds.dtype.kind in "iu":
        limits = np.iinfo(np.intp)
        if peak_inds.size and (
            np.any(peak_inds > limits.max) or np.any(peak_inds < limits.min)
        ):
            raise ValueError(
                "peak_inds contains a value outside the platform index range"
            )
        peak_inds = peak_inds.astype(np.intp, copy=False)

    radius = min(operator.index(search_radius), len(sig))
    width = 2 * radius + 1
    shifted = np.empty(len(peak_inds), dtype=np.intp)
    extreme = np.nanargmax if peak_up else np.nanargmin

    # Gather only the requested windows, in batches bounded by sample count.
    # A sliding window view itself does not copy the signal.
    if 0 < width <= min(len(sig), _PEAK_BLOCK_SIZE):
        full = (peak_inds >= radius) & (peak_inds < len(sig) - radius)
        windows = np.lib.stride_tricks.sliding_window_view(sig, width)
        batch_size = _PEAK_BLOCK_SIZE // width
        indices = np.flatnonzero(full)
        for start in range(0, len(indices), batch_size):
            rows = indices[start : start + batch_size]
            left = peak_inds[rows] - radius
            values = windows[left]
            # Give all-NaN rows a single valid sample at the original peak
            # so nanargmax and nanargmin leave those peaks in place.
            missing = np.isnan(values).all(axis=1)
            values[missing, radius] = 0
            shifted[rows] = left + extreme(values, axis=1)
        direct = np.flatnonzero(~full)
    else:
        direct = range(len(peak_inds))

    # Clipped and very wide windows can be searched directly without a copy.
    for i in direct:
        ind = peak_inds[i]
        left = max(0, ind - radius)
        local = sig[left : ind + radius + 1]
        if local.size and np.isnan(local).all():
            shifted[i] = ind
        else:
            shifted[i] = left + extreme(local)

    return shifted


# Rules for correct_beats, as fractions of the local median RR interval
_RR_MEDIAN_WINDOW = 11
_SHORT_RR = 0.5
_MERGED_RR_TOLERANCE = 0.3
_AMPLITUDE_RATIO = 2.0
_LONG_RR = 1.5
_MISSED_RR_TOLERANCE = 0.2
_MIN_MISSED_AMPLITUDE = 0.5
_SEARCH_RADIUS = 0.2
# Half-width in seconds of the window used to measure a beat's amplitude
_AMPLITUDE_HALF_WIDTH = 0.05


def correct_beats(signal, beat_indices, fs, fill_missed=False):
    """Remove extra beats from a series of detected beats, and fill missed ones.

    QRS detectors sometimes detect a beat twice, or detect a T wave or noise
    as a beat, and sometimes miss a beat altogether. This function uses the
    RR intervals around each beat, and the signal itself, to remove extra
    beats and optionally to add missed ones. Unlike :func:`correct_peaks`,
    which moves each beat to a nearby peak, it changes the number of beats.

    Parameters
    ----------
    signal : ndarray
        The 1d ECG signal that the beats were detected in. Missing samples
        (NaN) are interpolated.
    beat_indices : array_like
        The sample indices of the detected beats.
    fs : int, float
        The sampling frequency of the signal.
    fill_missed : bool, optional
        Whether to add beats where an RR interval is about a whole multiple
        of the local median RR interval and the signal shows a beat there.
        This is off by default, because long pauses can be real.

    Returns
    -------
    ndarray
        The sorted sample indices of the corrected beats.

    Notes
    -----
    Each rule compares an RR interval with the median of the 11 RR intervals
    around it. The amplitude of a beat is the peak-to-peak amplitude of the
    signal within 50 ms of it.

    - **Extra beats.** Where an RR interval is shorter than half the local
      median, the two beats are compared. If one has less than half the
      amplitude of the other, and removing it leaves an RR interval within
      30% of the local median, it is removed. Premature beats, which are
      followed by a longer interval, are kept, as are pairs of beats with
      similar amplitudes.
    - **Missed beats** (if ``fill_missed`` is True). Where an RR interval is
      more than 1.5 times the local median, and within 20% of a whole
      multiple of it, a beat is added at each expected position: at the
      largest deflection of the signal within 20% of the median RR interval.
      It is only added if its amplitude is at least half the median
      amplitude of the beats around it.

    Evaluated with :func:`bxb` on channel 0 of the MIT-BIH Arrhythmia
    Database, removing extra beats reduced the false detections of
    :func:`gqrs_detect` from 471 to 280, missing 19 more beats, and changed
    little for :func:`xqrs_detect`. Filling missed beats as well reduced the
    beats missed by ``xqrs_detect`` from 594 to 423, with 17 more false
    detections, but did not help ``gqrs_detect``. Results for other detectors
    and recordings will differ, so check them against reference annotations
    where possible.

    Examples
    --------
    >>> import wfdb
    >>> from wfdb import processing
    >>> record = wfdb.read_record("sample-data/100", layout="uniform", channels=[0])
    >>> signal, fs = record.signals.values[:, 0], record.metadata.fs
    >>> beats = processing.xqrs_detect(signal, fs, verbose=False)
    >>> corrected = processing.correct_beats(signal, beats, fs)

    """
    signal = np.asarray(signal)
    if signal.ndim != 1:
        raise ValueError("signal must be a 1d array")
    if not (np.isscalar(fs) and np.isreal(fs)) or not 0 < fs < np.inf:
        raise ValueError("fs must be a positive number")
    beats = np.asarray(beat_indices)
    if beats.ndim != 1:
        raise ValueError("beat_indices must be a 1d array")
    if beats.size and beats.dtype.kind not in "iu":
        if beats.dtype.kind != "f" or np.any(beats != np.round(beats)):
            raise TypeError("beat_indices must contain whole numbers")
    if beats.size and (np.min(beats) < 0 or np.max(beats) >= signal.shape[0]):
        raise ValueError("beat_indices must be within the signal")
    beats = np.unique(beats.astype(np.intp))

    signal = signal.astype(np.float64, copy=False)
    missing = ~np.isfinite(signal)
    if missing.all():
        # There are no amplitudes to compare
        return beats
    if missing.any():
        # Draw a line across each gap, so that it does not hide the signal around it
        # Only finite samples bordering a gap can contribute to interpolation.
        # Avoid gathering every valid index and value in a long recording.
        border = np.zeros_like(missing)
        border[1:] = missing[:-1]
        border[:-1] |= missing[1:]
        border &= ~missing
        anchors = np.flatnonzero(border)
        signal = signal.copy()
        signal[missing] = np.interp(np.flatnonzero(missing), anchors, signal[anchors])
    half_width = max(1, int(round(_AMPLITUDE_HALF_WIDTH * fs)))
    amplitudes = _beat_amplitudes(signal, beats, half_width)
    beats, amplitudes = _remove_extra_beats(beats, amplitudes)
    if fill_missed:
        beats = _fill_missed_beats(signal, beats, amplitudes, half_width)
    return beats


def _beat_amplitudes(signal, beats, half_width):
    """Return the peak-to-peak amplitude of the signal around each beat."""
    amplitudes = np.empty(len(beats))
    width = 2 * half_width + 1
    if width <= min(len(signal), _PEAK_BLOCK_SIZE):
        # Sorted beats with complete windows form one contiguous slice.
        first, stop = beats.searchsorted([half_width, len(signal) - half_width])
        windows = np.lib.stride_tricks.sliding_window_view(signal, width)
        batch_size = _PEAK_BLOCK_SIZE // width
        for start in range(first, stop, batch_size):
            end = min(start + batch_size, stop)
            left = beats[start:end] - half_width
            amplitudes[start:end] = np.ptp(windows[left], axis=1)
    else:
        first = stop = 0

    # Keep clipped windows and windows wider than a batch on the direct path.
    for i in chain(range(first), range(stop, len(beats))):
        beat = beats[i]
        window = signal[max(0, beat - half_width) : beat + half_width + 1]
        amplitudes[i] = np.ptp(window)
    return amplitudes


def _local_median_rr(beats):
    """Return the RR intervals and the median of those around each one.

    The window is reflected at the ends of the record rather than padded by
    repeating the first and last intervals. A repeated interval is counted
    five times in its own window, so a short interval next to the first or
    last beat becomes the local median itself and is never treated as short.
    """
    rr = np.diff(beats).astype(np.float64)
    return rr, median_filter(rr, size=_RR_MEDIAN_WINDOW, mode="reflect")


def _remove_extra_beats(beats, amplitudes):
    """Remove the weaker beat of short intervals that merge into normal ones."""
    while len(beats) >= 4:
        rr, median_rr = _local_median_rr(beats)
        short = np.flatnonzero(rr < _SHORT_RR * median_rr)
        remove = []
        resolved = set()
        # Resolve the shortest intervals first, one per neighbourhood, and
        # look again once the RR intervals have been updated
        for j in short[np.argsort(rr[short] / median_rr[short])]:
            if resolved & {j - 1, j, j + 1}:
                continue
            first, second = amplitudes[j], amplitudes[j + 1]
            # Without a deflection at either beat there is nothing to compare
            if not max(first, second) > 0:
                continue
            if second * _AMPLITUDE_RATIO <= first:
                drop = j + 1
                merged = rr[j] + rr[j + 1] if j + 1 < len(rr) else None
            elif first * _AMPLITUDE_RATIO <= second:
                drop = j
                merged = rr[j] + rr[j - 1] if j > 0 else None
            else:
                continue
            if (
                merged is not None
                and abs(merged / median_rr[j] - 1) >= _MERGED_RR_TOLERANCE
            ):
                continue
            remove.append(drop)
            resolved.add(j)
        if not remove:
            break
        beats = np.delete(beats, remove)
        amplitudes = np.delete(amplitudes, remove)
    return beats, amplitudes


def _fill_missed_beats(signal, beats, amplitudes, half_width):
    """Add beats in long intervals where the signal shows a beat."""
    if len(beats) < 4:
        return beats
    rr, median_rr = _local_median_rr(beats)
    added = []
    for j in np.flatnonzero(rr > _LONG_RR * median_rr):
        n_intervals = int(round(rr[j] / median_rr[j]))
        if abs(rr[j] / n_intervals / median_rr[j] - 1) > _MISSED_RR_TOLERANCE:
            continue
        nearby = np.median(amplitudes[max(0, j - 5) : j + 7])
        if not nearby > 0:
            continue
        radius = int(_SEARCH_RADIUS * median_rr[j])
        for k in range(1, n_intervals):
            expected = beats[j] + int(round(rr[j] * k / n_intervals))
            start = max(beats[j] + 1, expected - radius)
            stop = min(beats[j + 1], expected + radius + 1)
            window = signal[start:stop]
            beat = start + int(np.argmax(np.abs(window - np.median(window))))
            amplitude = np.ptp(
                signal[max(0, beat - half_width) : beat + half_width + 1]
            )
            # Add a beat only where the signal shows a deflection
            if amplitude > 0 and amplitude >= _MIN_MISSED_AMPLITUDE * nearby:
                added.append(beat)
    if not added:
        return beats
    return np.unique(np.concatenate([beats, np.asarray(added, dtype=np.intp)]))
