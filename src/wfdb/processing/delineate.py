"""ECG wave delineation with the wavelet transform."""

from fractions import Fraction

import numpy as np
from scipy import signal as sps
from scipy.ndimage import minimum_filter1d

from wfdb.io.annotation import Annotation

# The method is defined at 250 Hz, so signals are resampled to this rate
_FS = 250

# Quadratic spline wavelet (Mallat and Zhong, 1992): low-pass and high-pass
# filters of the algorithme a trous
_LOWPASS = (1 / 8, 3 / 8, 3 / 8, 1 / 8)
_HIGHPASS = (2.0, -2.0)

# A mark this close (s) to a sample that is not missing is kept
_GAP_EDGE = 0.01

# Values of ``num`` for wave onsets and ends, as written by ecgpuwave
_NUM_P, _NUM_QRS, _NUM_T = 0, 1, 2
# Values of ``num`` for T wave peaks: upright, inverted, and biphasic
_T_UPRIGHT, _T_INVERTED, _T_BIPHASIC = 0, 1, 4


def delineate(sig, fs, qrs_inds, record_name="delineate", extension="dln"):
    """Find the boundaries and peaks of the P, QRS and T waves of an ECG.

    This uses the wavelet-based delineator of Martinez et al. (2004). For
    each beat, the QRS complex is delineated around the given QRS location,
    and the T and P waves are searched for in windows after and before it.

    Parameters
    ----------
    sig : ndarray
        The 1d ECG signal, from a single lead. Missing samples (NaN) are
        interpolated, and a wave with its peak or a boundary more than 10 ms
        inside a gap is left out.
    fs : int, float
        The sampling frequency of the signal.
    qrs_inds : array_like
        The sample indices of the QRS complexes, from any QRS detector or
        from reference annotations. Each should be within about 50 ms of the
        main wave of its QRS complex. Locations that lead to the same QRS
        complex, such as a beat detected twice, count as one beat.
    record_name : str, optional
        The record name of the returned annotation.
    extension : str, optional
        The file extension of the returned annotation.

    Returns
    -------
    Annotation
        The wave boundaries and peaks, with the conventions of ``ecgpuwave``:
        ``(`` and ``)`` mark the onset and end of a wave, with ``num`` set
        to 0, 1 or 2 for the P wave, QRS complex and T wave, and ``p``,
        ``N`` and ``t`` mark their peaks. The ``num`` of a ``t`` is 0 for an
        upright T wave, 1 for an inverted one and 4 for a biphasic one, which
        has two peaks. A wave that is not found is left out, and an empty
        signal gives an empty annotation.

    Notes
    -----
    The signal is resampled to 250 Hz, and its wavelet transform is computed
    at scales :math:`2^1` to :math:`2^5` with the algorithme a trous and a
    quadratic spline wavelet. A wave shows in the transform as a pair of
    modulus maxima of opposite sign, with a zero crossing at its peak, and
    its onset and end are where the modulus falls below a fraction of the
    first and last maxima. QRS complexes are delineated at scale
    :math:`2^2`, and P and T waves at scale :math:`2^4`, or :math:`2^5` if
    they are not found at :math:`2^4`.

    This differs from the published method in two ways. A P or T wave is
    accepted if its maxima are large compared with the QRS complex of the
    same beat at the same scale, rather than with the root mean square of the
    transform over a long stretch, which misses small T waves when the QRS
    complexes are large. And all the significant maxima of a QRS complex
    that follow on from each other, of either sign, count as part of it, so
    that a notched wave does not end the complex early. The onset and end
    factors start from those of the paper, and some were adjusted on the QT
    Database (QTDB).

    On the QTDB, with QRS locations from :func:`xqrs_detect` and the better
    of the two leads for each annotation, the mean and standard deviation of
    the error against the manual annotations are 1.9 +/- 10.4 ms for the QRS
    onset, 0.0 +/- 21.1 ms for the QRS end and 0.8 +/- 30.3 ms for the T
    wave end. On the same beats, ``ecgpuwave`` gives -3.6 +/- 11.3 ms,
    -0.9 +/- 11.1 ms and 3.7 +/- 34.0 ms. The QRS onset and T wave end are
    similar, but ``ecgpuwave`` is better at the QRS end, mostly because of
    the paced records (see below). The script
    ``benchmarks/delineate_benchmark.py`` in the repository repeats this
    evaluation on the QTDB and on the Lobachevsky University Database (LUDB),
    which was not used to adjust the method.

    There are known weak spots:

    - A P wave is found in most beats that have none, such as in atrial
      fibrillation: in 291 of 402 such beats in the QTDB, and in 328 of 430
      in lead II of the LUDB. ``ecgpuwave`` does the same in 265 of the 402
      QTDB beats. Check the rhythm before relying on the P waves.
    - Paced QRS complexes are often cut short. In the paced QTDB records
      sel102 and sel104, the QRS end is on average 83 ms and 55 ms early.

    References
    ----------
    .. [1] J. P. Martinez, R. Almeida, S. Olmos, A. P. Rocha and P. Laguna,
       "A wavelet-based ECG delineator: evaluation on standard databases,"
       IEEE Transactions on Biomedical Engineering, vol. 51, no. 4,
       pp. 570-581, 2004. https://doi.org/10.1109/TBME.2003.821031

    Examples
    --------
    >>> record = wfdb.read_record(
    ...     "sample-data/100", kind="physical", layout="uniform", channels=[0]
    ... )
    >>> sig, fs = record.signals.values[:, 0], record.metadata.fs
    >>> qrs_inds = wfdb.processing.xqrs_detect(sig, fs)
    >>> ann = wfdb.processing.delineate(sig, fs, qrs_inds)

    """
    return _delineate(sig, fs, qrs_inds, record_name, extension)


def _delineate(sig, fs, qrs_inds, record_name, extension, params=None):
    """Delineate with optional parameter overrides, for tuning."""
    sig = np.asarray(sig, dtype=float)
    if sig.ndim != 1:
        raise ValueError("sig must be a 1d array")
    if fs <= 0:
        raise ValueError("fs must be positive")
    qrs_inds = np.unique(np.asarray(qrs_inds, dtype=np.int64))
    qrs_inds = qrs_inds[(qrs_inds >= 0) & (qrs_inds < len(sig))]

    missing = ~np.isfinite(sig)
    if missing.all():
        # Nothing to delineate, and the wavelet transform cannot pad an
        # empty signal
        waves, ratio = [], 1.0
    else:
        if missing.any():
            # Draw a line across each gap. A fixed value would put a step at
            # its ends, which looks like a wave.
            sig = sig.copy()
            sig[missing] = np.interp(
                np.flatnonzero(missing), np.flatnonzero(~missing), sig[~missing]
            )
        x, ratio = _resample(sig, fs)
        beats = np.unique(np.round(qrs_inds * ratio).astype(np.int64))
        beats = beats[beats < len(x)]
        waves = _Delineator(x, params).run(beats)

    if missing.any():
        # Leave out waves with a boundary or peak in a gap, away from its ends
        in_gap = minimum_filter1d(missing, 2 * int(round(_GAP_EDGE * fs)) + 1)
        waves = [
            wave
            for wave in waves
            if not any(in_gap[_original_sample(m[0], ratio, len(sig))] for m in wave)
        ]

    samples, symbols, nums = [], [], []
    for sample, symbol, num in sorted(mark for wave in waves for mark in wave):
        samples.append(_original_sample(sample, ratio, len(sig)))
        symbols.append(symbol)
        nums.append(num)

    return Annotation(
        record_name=record_name,
        extension=extension,
        sample=np.array(samples, dtype=np.int64),
        symbol=symbols,
        num=np.array(nums, dtype=np.int64),
        fs=fs,
    )


def _original_sample(sample, ratio, sig_len):
    """Convert a sample index at 250 Hz to one of the original signal."""
    return min(int(round(sample / ratio)), sig_len - 1)


def _resample(sig, fs):
    """Resample a signal to 250 Hz, and return it with the rate ratio."""
    ratio = Fraction(_FS) / Fraction(float(fs)).limit_denominator(1000)
    if ratio == 1 or len(sig) < 2:
        return sig, float(ratio)
    up, down = ratio.numerator, ratio.denominator
    # Resample around the mean. By default, the signal is taken to be 0 beyond its
    # ends, so an offset would put a step there, which looks like a wave.
    return sps.resample_poly(sig, up, down, padtype="mean"), float(ratio)


def _wavelet_transform(x, n_scales=5):
    """Compute the wavelet transform at scales 2^1 to 2^n_scales.

    Element ``k`` of the result, for ``k`` from 1 to ``n_scales``, is the
    transform at scale 2^k. Each is aligned with the signal so that a peak
    at sample ``n`` gives a positive value at ``n`` and a negative value at
    ``n + 1``.
    """
    pad = 3 * 2**n_scales
    padded = np.pad(x, pad, mode="edge")
    transforms = [None]
    lowpass = np.array([1.0])
    delay = 0.0
    for k in range(1, n_scales + 1):
        step = 2 ** (k - 1)
        highpass = _upsample(_HIGHPASS, step)
        filt = np.convolve(lowpass, highpass)
        center = delay + (len(highpass) - 1) / 2
        out = np.convolve(padded, filt)
        start = pad + int(np.floor(center))
        transforms.append(out[start : start + len(x)])
        lowpass = np.convolve(lowpass, _upsample(_LOWPASS, step))
        delay += (len(_LOWPASS) - 1) * step / 2
    return transforms


def _upsample(filt, step):
    """Insert step - 1 zeros between the taps of a filter."""
    out = np.zeros((len(filt) - 1) * step + 1)
    out[::step] = filt
    return out


def _modulus_maxima(w, start, stop, threshold=0.0):
    """Return the modulus maxima of w in [start, stop) above a threshold."""
    start, stop = max(start, 1), min(stop, len(w) - 1)
    if stop <= start:
        return np.array([], dtype=np.int64)
    a = np.abs(w[start - 1 : stop + 1])
    mid = a[1:-1]
    is_max = (mid >= a[:-2]) & (mid > a[2:]) & (mid > threshold)
    return np.flatnonzero(is_max) + start


def _zero_crossing(w, first, last):
    """Return the zero crossing of w between two maxima of opposite sign."""
    seg = w[first : last + 1]
    sign = np.sign(seg[0])
    crossings = np.flatnonzero(np.sign(seg[1:]) != sign)
    if len(crossings) == 0:
        return (first + last) // 2
    return first + int(crossings[0])


def _onset(w, peak, factor, limit):
    """Search back from a maximum for where its modulus falls off.

    The onset is the first sample before ``peak`` where the modulus of
    ``w`` falls below ``factor`` times its value at ``peak``, or reaches a
    local minimum, whichever comes first. The search stops at ``limit``.
    """
    level = factor * abs(w[peak])
    limit = max(limit, 0)
    n = peak
    while n > limit:
        if abs(w[n - 1]) < level:
            return n - 1
        if abs(w[n - 1]) > abs(w[n]) and n < peak:
            return n
        n -= 1
    return max(limit, 0)


def _offset(w, peak, factor, limit):
    """Search forward from a maximum for where its modulus falls off.

    The mirror image of :func:`_onset`.
    """
    level = factor * abs(w[peak])
    limit = min(limit, len(w) - 1)
    n = peak
    while n < limit:
        if abs(w[n + 1]) < level:
            return n + 1
        if abs(w[n + 1]) > abs(w[n]) and n > peak:
            return n
        n += 1
    return min(limit, len(w) - 1)


# Thresholds and search windows. The onset and end factors start from those
# of Martinez et al. (2004); qrs_end_neg and the P and T wave thresholds were
# adjusted on the QT Database.
_PARAMS = {
    "qrs_search_ms": 60,
    "qrs_pre": 0.06,
    "qrs_post": 0.09,
    "qrs_gap_ms": 40,
    "qrs_on_pos": 0.05,
    "qrs_on_neg": 0.07,
    "qrs_end_pos": 0.125,
    "qrs_end_neg": 0.05,
    "t_start_ms": 100,
    "t_rr": 0.7,
    "t_max_ms": 800,
    "t_rel": 0.1,
    "t_frac": 0.02,
    "t_on": 0.25,
    "t_end": 0.4,
    "p_back_ms": 300,
    "p_rr": 0.5,
    "p_gap_ms": 10,
    "p_rel": 0.25,
    "p_frac": 0.02,
    "p_on": 0.5,
    "p_end": 0.9,
}


def _ms(ms):
    """Convert a duration in milliseconds to samples at 250 Hz."""
    return int(round(ms * _FS / 1000))


class _Delineator:
    """Delineate the beats of one resampled signal."""

    def __init__(self, x, params=None):
        self.x = x
        self.w = _wavelet_transform(x)
        self.p = dict(_PARAMS, **(params or {}))

    def run(self, beats):
        """Return the waves, each a list of (sample, symbol, num) marks."""
        waves = []
        n = len(self.x)
        prev_end = 0
        beats, qrs = self._merge_overlapping(beats, [self.qrs(r) for r in beats])
        for i, r in enumerate(beats):
            if qrs[i] is None:
                continue
            on, peak, end, _ = qrs[i]
            if i + 1 < len(beats):
                rr = beats[i + 1] - r
            elif i > 0:
                rr = r - beats[i - 1]
            else:
                rr = _ms(800)
            nxt = qrs[i + 1] if i + 1 < len(beats) else None
            next_on = nxt[0] if nxt else n - 1
            # The size of this QRS complex at each scale, to judge P and T
            levels = {
                k: float(
                    np.max(np.abs(self.w[k][max(on - _ms(20), 0) : end + _ms(20)]))
                )
                for k in (4, 5)
            }

            p = self.p_wave(on, rr, prev_end, levels)
            if p is not None:
                p_on, p_peak, p_end = p
                waves.append(
                    [(p_on, "(", _NUM_P), (p_peak, "p", 0), (p_end, ")", _NUM_P)]
                )
            waves.append([(on, "(", _NUM_QRS), (peak, "N", 0), (end, ")", _NUM_QRS)])

            t = self.t_wave(r, end, rr, next_on, levels)
            prev_end = end
            if t is not None:
                t_on, t_peaks, t_end, t_num = t
                waves.append(
                    [(t_on, "(", _NUM_T)]
                    + [(tp, "t", t_num) for tp in t_peaks]
                    + [(t_end, ")", _NUM_T)]
                )
                prev_end = t_end
        return waves

    @staticmethod
    def _merge_overlapping(beats, qrs):
        """Keep one beat for each QRS complex.

        A detector can report one QRS complex twice. The two locations can
        lead to the same QRS peak, or to different peaks of the same complex,
        whose boundaries then overlap. Of overlapping complexes, keep the one
        with the larger wavelet maximum.
        """
        kept_beats, kept_qrs = [], []
        last = None
        for r, q in zip(beats, qrs):
            if q is not None and last is not None:
                prev = kept_qrs[last]
                if q[1] == prev[1] or q[0] <= prev[2]:
                    if q[3] > prev[3]:
                        kept_beats[last], kept_qrs[last] = r, q
                    continue
            kept_beats.append(r)
            kept_qrs.append(q)
            if q is not None:
                last = len(kept_qrs) - 1
        return kept_beats, kept_qrs

    def qrs(self, r):
        """Delineate the QRS complex near sample r.

        Return its onset, peak and end, and the size of its largest wavelet
        maximum, or None if no QRS complex is found.
        """
        p = self.p
        w1, w2 = self.w[1], self.w[2]
        search = _ms(p["qrs_search_ms"])
        maxima = _modulus_maxima(w2, r - search, r + search + 1)
        if len(maxima) == 0:
            return None
        main = maxima[np.argmax(np.abs(w2[maxima]))]
        level = abs(w2[main])

        # The main wave is the pair of maxima of opposite sign around main
        reach = _ms(80)
        near = _modulus_maxima(w2, main - reach, main + reach + 1, 0.1 * level)
        near = near[np.sign(w2[near]) != np.sign(w2[main])]
        if len(near) == 0:
            return None
        weight = np.abs(w2[near]) / (1 + np.abs(near - main) / reach)
        partner = near[np.argmax(weight)]
        first, last = sorted((main, partner))
        peak = _zero_crossing(w1, first, last)

        # Q and S waves, and notches, show as further significant maxima
        # before and after the pair. Each must follow on from the last.
        gap = _ms(p["qrs_gap_ms"])
        pre = _modulus_maxima(w2, first - _ms(80), first, p["qrs_pre"] * level)
        for m in pre[::-1]:
            if first - m > gap:
                break
            first = m
        post = _modulus_maxima(w2, last + 1, last + _ms(80) + 1, p["qrs_post"] * level)
        for m in post:
            if m - last > gap:
                break
            last = m

        on_factor = p["qrs_on_pos"] if w2[first] > 0 else p["qrs_on_neg"]
        end_factor = p["qrs_end_pos"] if w2[last] > 0 else p["qrs_end_neg"]
        on = _onset(w2, first, on_factor, first - _ms(80))
        end = _offset(w2, last, end_factor, last + _ms(80))
        return on, peak, end, level

    def _wave(self, start, stop, levels, rel, frac, on_factor, end_factor):
        """Find a P or T wave in [start, stop) at scale 2^4, else 2^5.

        A modulus maximum counts if it is at least ``rel`` times the largest
        one in the window and ``frac`` times the size of the QRS complex at
        the same scale.
        """
        for k in (4, 5):
            w = self.w[k]
            maxima = _modulus_maxima(w, start, stop)
            if len(maxima) < 2:
                continue
            top = np.max(np.abs(w[maxima]))
            threshold = max(rel * top, frac * levels[k])
            maxima = maxima[np.abs(w[maxima]) >= threshold]
            # The wave is the largest pair of adjacent maxima of opposite sign
            pairs = [
                (abs(w[a]) + abs(w[b]), j)
                for j, (a, b) in enumerate(zip(maxima[:-1], maxima[1:]))
                if np.sign(w[a]) != np.sign(w[b])
            ]
            if not pairs:
                continue
            j = max(pairs)[1]
            first, last = maxima[j], maxima[j + 1]
            peaks = [_zero_crossing(w, first, last)]

            # A third maximum of alternating sign, as large as the smaller of
            # the pair, makes the wave biphasic
            smaller = min(abs(w[first]), abs(w[last]))
            biphasic = False
            if j + 2 < len(maxima):
                third = maxima[j + 2]
                if np.sign(w[third]) != np.sign(w[last]) and abs(w[third]) > smaller:
                    peaks.append(_zero_crossing(w, last, third))
                    last, biphasic = third, True
            if not biphasic and j > 0:
                before = maxima[j - 1]
                if np.sign(w[before]) != np.sign(w[first]) and abs(w[before]) > smaller:
                    peaks.insert(0, _zero_crossing(w, before, first))
                    first, biphasic = before, True

            on = _onset(w, first, on_factor, max(start - _ms(100), 0))
            end = _offset(w, last, end_factor, min(stop + _ms(100), len(w) - 1))
            # The wave is upright when the transform falls through its peak
            upright = w[first] > 0
            return on, peaks, end, biphasic, upright
        return None

    def t_wave(self, r, qrs_end, rr, next_on, levels):
        """Find the T wave of the beat at r."""
        p = self.p
        start = max(r + _ms(p["t_start_ms"]), qrs_end + 1)
        stop = r + min(int(p["t_rr"] * rr), _ms(p["t_max_ms"]))
        stop = min(stop, next_on - _ms(40))
        if stop - start < _ms(40):
            return None
        found = self._wave(
            start, stop, levels, p["t_rel"], p["t_frac"], p["t_on"], p["t_end"]
        )
        if found is None:
            return None
        on, peaks, end, biphasic, upright = found
        on = max(on, qrs_end + 1)
        end = min(end, next_on - 1)
        if biphasic:
            num = _T_BIPHASIC
        else:
            num = _T_UPRIGHT if upright else _T_INVERTED
        return on, peaks, end, num

    def p_wave(self, qrs_on, rr, prev_end, levels):
        """Find the P wave before the QRS complex that starts at qrs_on."""
        p = self.p
        start = qrs_on - min(_ms(p["p_back_ms"]), int(p["p_rr"] * rr))
        start = max(start, prev_end + 1)
        stop = qrs_on - _ms(p["p_gap_ms"])
        if stop - start < _ms(40):
            return None
        found = self._wave(
            start, stop, levels, p["p_rel"], p["p_frac"], p["p_on"], p["p_end"]
        )
        if found is None:
            return None
        on, peaks, end, _, _ = found
        on = max(on, prev_end + 1)
        end = min(end, qrs_on - 1)
        # A P wave has a single peak, the larger lobe if it is biphasic
        peak = peaks[0]
        if len(peaks) == 2:
            peak = max(peaks, key=lambda q: abs(self.x[q] - self.x[on]))
        return on, peak, end
