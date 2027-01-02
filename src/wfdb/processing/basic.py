from datetime import date, timedelta

import numpy as np
import pandas as pd
from scipy import signal

from wfdb.io.annotation import Annotation
from wfdb.processing._api_aliases import keyword_alias
from wfdb.processing._signal_quality import _require_int


def resample_ann(ann_sample, fs, fs_target, *, output_length=None):
    """Round annotation indices to the nearest sample at the target frequency.

    An annotation exactly halfway between two samples maps to the later sample.
    Rounding by frequency alone can place a trailing annotation past the last
    sample. Pass ``output_length=len(y)`` for a signal `y` returned by `resample_sig`
    to cap these indices at the last sample.

    For alignment to the actual output grid instead of the sampling frequency
    ratio, use `resample_singlechan` or `resample_multichan`.

    Parameters
    ----------
    ann_sample : ndarray
        Array of annotation locations.
    fs : int
        The starting sampling frequency.
    fs_target : int
        The desired sampling frequency.
    output_length : int, optional
        Number of samples in the resampled signal. Must be positive. If omitted,
        no upper bound is applied.

    Returns
    -------
    ndarray
        Array of resampled annotation locations.

    """
    # Applying a rounded ratio first can shift exact sample boundaries down by one.
    scaled = np.asarray(ann_sample, dtype=np.float64) * fs_target
    new_sample = np.floor(scaled / fs + 0.5).astype(np.int64)
    if output_length is None:
        return new_sample

    if isinstance(output_length, bool) or not isinstance(
        output_length, (int, np.integer)
    ):
        raise TypeError("output_length must be an integer")
    if output_length < 1:
        raise ValueError("output_length must be positive")
    return np.minimum(new_sample, int(output_length) - 1)


def resample_sig(x, fs, fs_target):
    """Resample a signal to a different frequency.

    Parameters
    ----------
    x : ndarray
        Array containing the signal.
    fs : int, float
        The original sampling frequency.
    fs_target : int, float
        The target frequency.

    Returns
    -------
    resampled_x : ndarray
        Array of the resampled signal values. Each NaN in `x` marks the nearest
        output sample as NaN, with ties going to the later sample. When the
        output spacing is less than two input samples, all output positions
        less than one input sample away from a NaN are marked.
    resampled_t : ndarray
        Array of the resampled signal locations.

    Raises
    ------
    ValueError
        If the target frequency would yield fewer than one sample.

    """
    input_length = x.shape[0]

    # Use Python scalars so the length calculation cannot overflow a narrow
    # NumPy rate or round the sample count to single precision.
    if isinstance(fs, np.number):
        fs = fs.item()
    if isinstance(fs_target, np.number):
        fs_target = fs_target.item()

    if fs == fs_target:
        return x, np.arange(input_length, dtype=np.float64)

    new_length = int(input_length * fs_target / fs)
    if new_length == 0:
        raise ValueError("The resampled signal would contain no samples")

    # Fill NaN values before resampling. Leading and trailing NaN values take
    # the nearest valid value, since interpolate() leaves leading ones as NaN.
    nan_mask = np.isnan(x).ravel()
    if nan_mask.any():
        x = pd.Series(x.reshape((-1,))).interpolate(limit_direction="both").values
    # SciPy uses only the origin and spacing. Supply both even for a single
    # input sample, without allocating a timestamp for every input sample.
    resampled_x, resampled_t = signal.resample(x, num=new_length, t=(0.0, 1.0))
    assert resampled_x.shape == resampled_t.shape and resampled_x.shape[0] == new_length
    assert np.all(np.diff(resampled_t) > 0)

    # Use the actual grid, since new_length can be rounded down.
    if nan_mask.any():
        if input_length >= 2 * new_length:
            # Map gaps like annotations so a midpoint cannot fall between
            # two open intervals and a trailing gap stays on the last sample.
            missing = resample_ann(
                np.flatnonzero(nan_mask),
                input_length,
                new_length,
                output_length=new_length,
            )
        else:
            missing = _resampled_gap_mask(nan_mask, new_length)
        resampled_x[missing] = np.nan

    return resampled_x, resampled_t


def _resampled_gap_mask(nan_mask, new_length):
    """Mark output positions strictly less than one input sample from a gap."""
    # A run of missing inputs [a, b) affects exactly the output indices j
    # with a - 1 < j * input_length / new_length < b. Map just the run
    # boundaries, using integer arithmetic to keep aligned samples exact.
    input_length = len(nan_mask)
    edges = np.flatnonzero(np.diff(nan_mask, prepend=False, append=False))
    edges = edges.astype(np.int64, copy=False)
    starts, stops = edges[::2], edges[1::2]
    starts[:] = np.maximum(0, (starts - 1) * new_length // input_length + 1)
    stops[:] = (stops * new_length + input_length - 1) // input_length

    # Alternate valid and missing runs. A zero-length valid run between
    # gaps means no output sample landed on the intervening valid input.
    lengths = np.diff(edges, prepend=0, append=new_length)
    missing = np.zeros(len(lengths), dtype=bool)
    missing[1::2] = True
    return np.repeat(missing, lengths)


def _resample_paired_ann(ann, fs_target, input_length, output_length):
    """Keep annotations paired with the samples returned by resample_sig.

    Each annotation moves to the nearest output sample, rounding half up, and is
    clamped to the final sample when downsampling truncates the last interval.
    """
    samples = np.asarray(ann.sample)
    if not np.all((samples >= 0) & (samples < input_length)):
        raise ValueError("Annotation indices must lie within the input signal")

    # Map onto the grid resample_sig produced, rounding half up to the nearest
    # output sample: a truncated position lands one sample before its event
    # whenever the event falls in the later half of an output interval. Events in
    # the remaining fraction of an interval share the final sample, retaining
    # their order. Widen before scaling so integer annotations cannot overflow.
    scaled = samples.astype(np.float64, copy=False) * output_length / input_length
    new_sample = np.floor(scaled + 0.5).astype(np.int64)
    np.minimum(new_sample, output_length - 1, out=new_sample)
    return Annotation(
        record_name=ann.record_name,
        extension=ann.extension,
        sample=new_sample,
        symbol=ann.symbol,
        subtype=ann.subtype,
        chan=ann.chan,
        num=ann.num,
        aux_note=ann.aux_note,
        fs=fs_target,
        label_store=ann.label_store,
        description=ann.description,
        custom_labels=ann.custom_labels,
        contained_labels=ann.contained_labels,
    )


def resample_singlechan(x, ann, fs, fs_target):
    """Resample a single-channel signal with its annotations.

    Annotations must lie within the input signal. Each annotation is placed on
    the nearest output sample, rounding half up. If downsampling truncates the
    final interval, its annotations are kept on the last output sample.

    Parameters
    ----------
    x: ndarray
        The signal array.
    ann : WFDB Annotation
        The WFDB annotation object.
    fs : int, float
        The original frequency.
    fs_target : int, float
        The target frequency.

    Returns
    -------
    resampled_x : ndarray
        Array of the resampled signal values.
    resampled_ann : WFDB Annotation
        Annotation with resampled locations and the original label fields,
        custom definitions and label summary, if present.

    Raises
    ------
    ValueError
        If an annotation is outside the input signal or the target frequency
        would yield fewer than one sample.

    """
    resampled_x, _ = resample_sig(x, fs, fs_target)
    resampled_ann = _resample_paired_ann(ann, fs_target, len(x), len(resampled_x))
    return resampled_x, resampled_ann


def resample_multichan(xs, ann, fs, fs_target, resamp_ann_chan=0):
    """Resample multiple channels with their annotations.

    Annotations must lie within the input signal. Each annotation is placed on
    the nearest output sample, rounding half up. If downsampling truncates the
    final interval, its annotations are kept on the last output sample.

    Parameters
    ----------
    xs: ndarray
        The signal array.
    ann : WFDB Annotation
        The WFDB annotation object.
    fs : int, float
        The original frequency.
    fs_target : int, float
        The target frequency.
    resamp_ann_chan : int, optional
        The signal channel used to compute new annotation indices.

    Returns
    -------
    ndarray
        Array of the resampled signal values.
    resampled_ann : WFDB Annotation
        Annotation with resampled locations and the original label fields,
        custom definitions and label summary, if present.

    Raises
    ------
    ValueError
        If an annotation is outside the input signal or the target frequency
        would yield fewer than one sample.

    """
    assert resamp_ann_chan < xs.shape[1]

    lx = []
    for chan in range(xs.shape[1]):
        resampled_x, _ = resample_sig(xs[:, chan], fs, fs_target)
        lx.append(resampled_x)

    resampled_ann = _resample_paired_ann(
        ann, fs_target, len(xs), len(lx[resamp_ann_chan])
    )

    return np.column_stack(lx), resampled_ann


@keyword_alias("sig", "signal")
def normalize_bound(sig, lb=0, ub=1):
    """Normalize a signal between the lower and upper bound.

    Integer and floating-point signals are shifted by their minimum before
    scaling to retain small differences when samples have a large common
    offset. Integer signals are shifted before conversion to floating point.
    The result is clipped to the bounds. A constant signal is normalized to
    the midpoint of the bounds.

    Parameters
    ----------
    signal : ndarray
        Original signal to be normalized. ``sig`` remains an alias.
    lb : int, float, optional
        Lower bound.
    ub : int, float, optional
        Upper bound.

    Returns
    -------
    ndarray
        Normalized signal.

    """
    if isinstance(lb, np.integer):
        lb = int(lb)
    if isinstance(ub, np.integer):
        ub = int(ub)

    min_v = np.min(sig)
    max_v = np.max(sig)
    if max_v == min_v:
        # Widen small NumPy scalars before combining them with Python bounds.
        if isinstance(lb, (np.float16, np.float32)):
            lb = float(lb)
        if isinstance(ub, (np.float16, np.float32)):
            ub = float(ub)
        # Opposite signs can overflow the difference, like signs the sum.
        if lb < 0 < ub or ub < 0 < lb:
            mid = (lb + ub) / 2
        else:
            mid = ub - (ub - lb) / 2
        return np.zeros_like(np.asanyarray(sig), dtype=np.float64) + mid
    if isinstance(min_v, np.integer) and isinstance(max_v, np.integer):
        min_v, max_v = int(min_v), int(max_v)
        coef = (ub - lb) / (max_v - min_v)
        # Unsigned subtraction wraps to the exact nonnegative distance from
        # the minimum, for every integer dtype (even signed int64)
        shifted = np.asanyarray(sig).astype(np.uint64, copy=False) - np.uint64(
            min_v % (1 << 64)
        )
        result = shifted.astype(np.float64) * coef + lb
    else:
        if isinstance(min_v, (date, timedelta, np.datetime64)):
            raise TypeError("normalize_bound requires numeric signal values")
        dtype = np.asanyarray(sig).dtype
        if (
            np.issubdtype(dtype, np.floating)
            and min_v < 0 < max_v
            and np.isfinite(min_v)
            and np.isfinite(max_v)
            and max_v >= np.finfo(dtype).max + min_v
        ):
            # The range overflows the dtype, so halve before subtracting.
            # Divide first to avoid rounding a very small scale factor.
            half_min = min_v * 0.5
            shifted = np.subtract(np.multiply(sig, 0.5), half_min)
            fraction = np.divide(shifted, max_v * 0.5 - half_min, dtype=dtype.type)
        else:
            fraction = np.subtract(sig, min_v) / (max_v - min_v)
        if (
            np.issubdtype(dtype, np.floating)
            and dtype.type in (np.float16, np.float32)
            and isinstance(lb, (int, float, np.floating))
            and isinstance(ub, (int, float, np.floating))
            and abs(float(ub) - float(lb)) > float(np.finfo(dtype).max)
        ):
            # The bounds may each fit in the dtype even if their span does not.
            wide_lb = float(lb) if isinstance(lb, np.floating) else lb
            wide_ub = float(ub) if isinstance(ub, np.floating) else ub
            result = fraction.astype(np.float64) * (wide_ub - wide_lb) + wide_lb
        else:
            result = fraction * (ub - lb) + lb
    # Rounding can put a value just past a bound, so keep it within them
    return np.clip(result, min(lb, ub), max(lb, ub))


@keyword_alias("sig", "signal")
def smooth(sig, window_size):
    """Apply a uniform moving average filter to a signal.

    Parameters
    ----------
    signal : ndarray
        The signal to smooth. ``sig`` remains an alias.
    window_size : int
        The width of the moving average filter.

    Returns
    -------
    ndarray
        The convolved input signal with the desired box waveform. The result
        has the length of ``signal``, also when ``window_size`` exceeds it.
        Samples outside the signal count as zero, which pulls the values
        within half a window of either end toward zero.

    """
    window_size = _require_int(window_size, "window_size", 1)
    box = np.ones(window_size) / window_size
    return signal.convolve(sig, box, mode="same", method="direct")


def get_filter_gain(b, a, f_gain, fs):
    """Given filter coefficients, return the gain at a particular frequency.

    Parameters
    ----------
    b : list
        List of linear filter b coefficients.
    a : list
        List of linear filter a coefficients.
    f_gain : int, float
        The frequency at which to calculate the gain, in the same units as
        `fs`. Evaluated at this frequency, including the Nyquist frequency.
    fs : int, float
        The sampling frequency of the system.

    Returns
    -------
    gain : int, float
        The passband gain at the desired frequency.

    """
    # Avoid overflow when doubling a narrow integer and rounding in single precision.
    w_gain = float(f_gain) * 2 * np.pi / float(fs)
    _, h = signal.freqz(b, a, worN=[w_gain])
    return abs(h[0])


def normalize(X):
    """Scale input vector to unit norm (vector length).

    Parameters
    ----------
    X : ndarray
        The vector to normalize.

    Returns
    -------
    ndarray
        The normalized vector.

    """
    return X / np.linalg.norm(X)
