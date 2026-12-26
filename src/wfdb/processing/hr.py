import operator
import posixpath

import numpy as np

from wfdb.io import download
from wfdb.io._coreio import warn_deprecated_pn_dir
from wfdb.io.annotation import is_qrs, rdann, wrann
from wfdb.processing._api_aliases import keyword_alias


@keyword_alias("sig_len", "n_samples")
@keyword_alias("qrs_inds", "qrs_indices")
def compute_hr(sig_len, qrs_inds, fs):
    """Compute instantaneous heart rate from peak indices.

    The rate from each RR interval is assigned to the samples after its second
    beat, up to and including the next beat. After the last beat, the rate
    from the last RR interval is used up to the end of the signal.

    Parameters
    ----------
    n_samples : int
        The length of the one-dimensional heart-rate result. ``sig_len``
        remains an alias.
    qrs_indices : ndarray
        The QRS index locations, in strictly increasing order. ``qrs_inds``
        remains an alias.
    fs : int, float
        The corresponding signal's sampling frequency.

    Returns
    -------
    heart_rate : ndarray
        An array of the instantaneous heart rate, with the length of the
        corresponding signal. Contains numpy.nan where heart rate could
        not be computed.

    Raises
    ------
    ValueError
        If `n_samples` is not a non-negative integer, if `fs` is not a positive
        finite number, or if `qrs_indices` is not strictly increasing.

    """
    if (
        isinstance(sig_len, bool)
        or not isinstance(sig_len, (int, np.integer))
        or sig_len < 0
    ):
        raise ValueError(f"n_samples must be a non-negative integer, got {sig_len!r}")
    if (
        isinstance(fs, bool)
        or not isinstance(fs, (int, float, np.number))
        or not np.isfinite(fs)
        or fs <= 0
    ):
        raise ValueError(f"fs must be a positive finite sampling frequency, got {fs!r}")

    # Compare neighbours directly, since np.diff wraps for unsigned integers.
    q = np.asarray(qrs_inds)
    not_increasing = np.flatnonzero(q[1:] <= q[:-1])
    if not_increasing.size:
        i = not_increasing[0]
        raise ValueError(
            "qrs_inds must be strictly increasing, but "
            f"qrs_inds[{i}] = {q[i]} is followed by qrs_inds[{i + 1}] = {q[i + 1]}"
        )

    heart_rate = np.full(sig_len, np.nan, dtype="float32")

    if len(qrs_inds) < 2:
        return heart_rate

    # The rate from each RR interval holds from just after its second beat up
    # to the next beat, or to the end of the signal after the last one.
    for i in range(0, len(qrs_inds) - 1):
        a = qrs_inds[i]
        b = qrs_inds[i + 1]
        # Add one in Python so slice bounds cannot wrap at the NumPy dtype limit.
        start = operator.index(b) + 1
        end = operator.index(qrs_inds[i + 2]) + 1 if i + 2 < len(qrs_inds) else sig_len
        rr = (b - a) * (1.0 / fs) * 1000
        hr = 60000.0 / rr
        heart_rate[start:end] = hr

    return heart_rate


@keyword_alias("qrs_locs", "qrs_locations")
def calc_rr(
    qrs_locs,
    fs=None,
    min_rr=None,
    max_rr=None,
    qrs_units="samples",
    rr_units="samples",
):
    """Compute R-R intervals from QRS indices by extracting the time differences.

    Parameters
    ----------
    qrs_locations : ndarray
        1d array of QRS locations. ``qrs_locs`` remains an alias.
    fs : float, optional
        Sampling frequency of the original signal. Needed if
        `qrs_units` does not match `rr_units`.
    min_rr : float, optional
        The minimum allowed R-R interval, inclusive, in `rr_units`.
    max_rr : float, optional
        The maximum allowed R-R interval, inclusive, in `rr_units`.
    qrs_units : str, optional
        The time unit of `qrs_locations`. Must be one of: 'samples',
        'seconds'.
    rr_units : str, optional
        The desired time unit of the returned R-R intervals in. Must be
        one of: 'samples', 'seconds'.

    Returns
    -------
    rr : ndarray
        Array of R-R intervals.

    """
    # Validate arguments first, so the result does not depend on the input length
    valid_units = ("samples", "seconds")
    if qrs_units not in valid_units:
        raise ValueError(f"qrs_units must be one of {valid_units}, got {qrs_units!r}")
    if rr_units not in valid_units:
        raise ValueError(f"rr_units must be one of {valid_units}, got {rr_units!r}")
    if qrs_units != rr_units and (fs is None or not np.isfinite(fs) or fs <= 0):
        raise ValueError(
            "A positive sampling frequency fs is required when converting "
            "between 'samples' and 'seconds'."
        )

    rr = np.diff(qrs_locs)

    # Empty input qrs_locs
    if not len(rr):
        return rr

    # Convert to desired output rr units if needed
    if qrs_units != rr_units:
        if qrs_units == "samples" and rr_units == "seconds":
            rr = rr / fs
        else:
            rr = rr * fs

    return _filter_rr(rr, min_rr, max_rr)


def _filter_rr(rr, min_rr, max_rr):
    """Keep R-R intervals within the inclusive limits."""
    if min_rr is not None:
        rr = rr[rr >= min_rr]

    if max_rr is not None:
        rr = rr[rr <= max_rr]

    return rr


def calc_mean_hr(rr, fs=None, min_rr=None, max_rr=None, rr_units="samples"):
    """Compute mean heart rate in beats per minute, from a set of R-R intervals.

    Returns 0 if `rr` is empty, or if `min_rr` or `max_rr` excludes every
    interval.

    Parameters
    ----------
    rr : array_like
        Array of R-R intervals.
    fs : int, float
        The corresponding signal's sampling frequency. Required if
        `rr_units` is 'samples'.
    min_rr : float, optional
        The minimum allowed R-R interval, inclusive, in `rr_units`.
    max_rr : float, optional
        The maximum allowed R-R interval, inclusive, in `rr_units`.
    rr_units : str, optional
        The time units of the input R-R intervals. Must be one of:
        'samples', 'seconds'.

    Returns
    -------
    mean_hr : float
        The mean heart rate in beats per minute.

    """
    # Validate arguments first, so the result does not depend on the input length
    valid_units = ("samples", "seconds")
    if rr_units not in valid_units:
        raise ValueError(f"rr_units must be one of {valid_units}, got {rr_units!r}")
    if rr_units == "samples" and (fs is None or not np.isfinite(fs) or fs <= 0):
        raise ValueError(
            "A positive sampling frequency fs is required when rr_units='samples'."
        )

    rr = _filter_rr(np.asarray(rr), min_rr, max_rr)

    # Check after filtering, so that no intervals left also gives 0
    if not len(rr):
        return 0

    mean_rr = np.mean(rr)

    mean_hr = 60 / mean_rr

    # Convert to bpm
    if rr_units == "samples":
        mean_hr = mean_hr * fs

    return mean_hr


@warn_deprecated_pn_dir
def ann2rr(
    record_name,
    extension,
    pn_dir=None,
    start_time=None,
    stop_time=None,
    format=None,
    as_array=True,
    all_annotations=False,
):
    """Obtain RR interval series from ECG annotation files.

    By default, only QRS (beat) annotations are used. The first interval
    is measured from the beginning of the record to the first selected
    annotation.

    Parameters
    ----------
    record_name : str
        The record name of the WFDB annotation file. ie. for file '100.atr',
        record_name='100'.
    extension : str
        The annotatator extension of the annotation file. ie. for  file
        '100.atr', extension='atr'.
    pn_dir : str, optional
        Option used to stream data from Physionet. The PhysioNet database
        directory from which to find the required annotation file. eg. For
        record '100' in 'http://physionet.org/content/mitdb': pn_dir='mitdb'.
    start_time : float, optional
        The time in the record, in seconds, from which to start. Only
        intervals ending at or after this time are returned, and the first
        interval is measured from this time.
    stop_time : float, optional
        The time in the record, in seconds, at which to stop. Only
        intervals ending at or before this time are returned.
    format : str, optional
        Print intervals in the specified format: 's' (seconds), 'm' (minutes)
        or 'h' (hours). The default, 'None', gives sample intervals. Any
        other value raises a ValueError. WFDB's ann2rr also accepts 't', which
        prints the time at the end of each interval rather than the interval
        itself; that is not supported here.
    as_array : bool, optional
        If True, return an 'ndarray', else print the output.
    all_annotations : bool, optional
        If True, include all annotation types, rather than only QRS
        annotations. This retains the behavior of earlier versions and
        corresponds to the WFDB ann2rr application's -A option.

    Returns
    -------
    out_interval : ndarray or None
        The intervals in the requested units, or None when printing.
        An empty array is returned if no annotations are selected.

    Raises
    ------
    ValueError
        If `format` is not one of None, 's', 'm' or 'h', if `start_time` is
        after `stop_time`, or if the annotation file has no sampling
        frequency and `format`, `start_time` or `stop_time` needs one.

    Examples
    --------
    >>> from wfdb import processing
    >>> rr = processing.ann2rr('100', 'atr', pn_dir='mitdb')
    >>> rr[:2]
    array([ 77, 293])

    """
    if format not in (None, "s", "m", "h"):
        raise ValueError(f"format must be None, 's', 'm' or 'h', not {format!r}")

    if start_time is not None and stop_time is not None and start_time > stop_time:
        raise ValueError("start_time must not be after stop_time")

    if (pn_dir is not None) and ("." not in pn_dir):
        dir_list = pn_dir.split("/")
        pn_dir = posixpath.join(
            dir_list[0], download.get_version(dir_list[0]), *dir_list[1:]
        )

    ann = rdann(
        record_name, extension, pn_dir=pn_dir, return_label_elements=["label_store"]
    )

    if ann.fs is None and (
        format in ("s", "m", "h") or start_time is not None or stop_time is not None
    ):
        raise ValueError(
            "The annotation file has no sampling frequency, so times and "
            "intervals in seconds, minutes or hours cannot be computed"
        )

    samples = ann.sample
    if not all_annotations:
        samples = samples[np.isin(ann.label_store, np.flatnonzero(is_qrs))]

    # Select annotations by their time in the record, as WFDB's ann2rr -f
    # and -t do, and measure the first interval from the start time. Halves
    # round up, as in the WFDB library.
    start = 0
    if start_time is not None:
        start = int(start_time * ann.fs + 0.5)
        samples = samples[samples >= start]
    if stop_time is not None:
        samples = samples[samples <= int(stop_time * ann.fs + 0.5)]

    rr_interval = calc_rr(samples, fs=ann.fs)
    if samples.size:
        rr_interval = np.insert(rr_interval, 0, samples[0] - start)

    if format == "s":
        out_interval = rr_interval / ann.fs
    elif format == "m":
        out_interval = rr_interval / ann.fs / 60
    elif format == "h":
        out_interval = rr_interval / ann.fs / (60 * 60)
    else:
        # Sample intervals need no sampling frequency
        out_interval = np.asarray(rr_interval, dtype=np.int64)

    if as_array:
        return out_interval
    else:
        print(*out_interval, sep="\n")


def rr2ann(rr_array, record_name, extension, fs=250, as_time=False):
    """Create an annotation file from an array of intervals.

    The intervals should usually be a Numpy array in the format produced by `ann2rr`.
    (For exceptions, see the `as_time` parameter below.). An optional second column may
    be provided which gives the respective annotation mnemonic.

    Times and cumulative intervals are rounded to the nearest sample with halves
    rounding up, as in the WFDB library. When `as_time` is False, zero and negative
    intervals are skipped, matching WFDB's ``rr2ann``. Unlike WFDB's ``rr2ann``, a
    time of 0 is kept when `as_time` is True.

    Parameters
    ----------
    rr_array : ndarray
        A Numpy array consisting of the input RR intervals. If `as_time` is
        set to True, then the input should consist of times of occurences. If,
        the shape of the input array is '(n_annot,2)', then treat the second
        column as the annotation mnemonic ('N', 'V', etc.). If a second column
        is not specified, then the default annotation will the '"' which
        specifies a comment. Use ``ann2rr(..., all_annotations=True)`` to
        include these comment annotations when extracting intervals.
    record_name : str
        The record name of the WFDB annotation file. ie. for file '100.atr',
        record_name='100'.
    extension : str
        The annotatator extension of the annotation file. ie. for  file
        '100.atr', extension='atr'.
    fs : float, int, optional
        Assume the specified sampling frequency. This option has no effect
        unless the `as_time` parameter is set to convert to samples; in this
        case, a sampling frequency of 250 Hz is assumed if this option is
        omitted.
    as_time : bool
        Interpret the input as times of occurrence (if True), rather than as
        samples (if False). There is not currently a way to input RR intervals
        in time format between beats. For example, 0.2 seconds between beats
        1->2, 0.3 seconds between beats 2->3, etc.

    Returns
    -------
    N/A

    Raises
    ------
    ValueError
        If `rr_array` contains non-finite values (NaN or infinity).

    Examples
    --------
    Using times of occurrence as input:

    >>> import numpy as np
    >>> from wfdb import processing
    >>> rr_array = np.array([[0.2, 0.6, 1.3], ['V', 'N', 'V']]).T
    >>> processing.rr2ann(rr_array, 'time_ann', 'atr', fs=100, as_time=True)

    Using samples as input:

    >>> rr_array = np.array([4, 17, 18, 16])
    >>> processing.rr2ann(rr_array, 'sample_ann', 'atr')

    """
    rr_array = np.asarray(rr_array)
    try:
        ann_sample = rr_array[:, 0]
    except IndexError:
        ann_sample = rr_array

    try:
        ann_symbol = rr_array[:, 1].tolist()
    except IndexError:
        ann_symbol = rr_array.shape[0] * ['"']

    # With a symbol column, the array holds strings, so convert the numbers.
    # Halves round up, as in the WFDB library.
    values = ann_sample.astype(np.float64)
    if not np.all(np.isfinite(values)):
        raise ValueError("rr_array must only contain finite values")
    if as_time:
        ann_sample = np.floor(fs * values + 0.5).astype(np.int64)
    else:
        # Skip zero and negative intervals, as WFDB's rr2ann does.
        keep = values > 0
        values = values[keep]
        ann_symbol = [sym for sym, k in zip(ann_symbol, keep) if k]
        # Sum as floats and round once, so fractional intervals don't drift.
        ann_sample = np.floor(np.cumsum(values) + 0.5).astype(np.int64)

    wrann(record_name, extension, ann_sample, symbol=ann_symbol)
