import posixpath

import numpy as np
import pandas as pd

from wfdb.io import annotation, download
from wfdb.io._coreio import warn_deprecated_pn_dir
from wfdb.io._deprecation import deprecated_legacy_name
from wfdb.io.record import rdrecord


@deprecated_legacy_name("sigavg", "average_beats")
@warn_deprecated_pn_dir
def sigavg(
    record_name,
    extension,
    pn_dir=None,
    return_df=False,
    start_range=-0.05,
    stop_range=0.05,
    ann_type="all",
    start_time=0,
    stop_time=-1,
    verbose=False,
):
    """Average a recurring waveform in a signal to reduce the noise.

    A common problem in signal processing is to determine the shape of a recurring
    waveform in the presence of noise. If the waveform recurs periodically (for example,
    once per second) the signal can be divided into segments of an appropriate length
    (one second in this example), and the segments can be averaged to reduce the
    amplitude of any noise that is uncorrelated with the signal. Typically, noise is
    reduced by a factor of the square root of the number of segments included in the
    average. For physiologic signals, the waveforms of interest are usually not strictly
    periodic, however. This function averages such waveforms by defining segments
    (averaging windows) relative to the locations of waveform annotations. By default,
    all QRS (beat) annotations for the specified annotator are included.

    Parameters
    ----------
    record_name : str
        The name of the WFDB record to be read, without any file
        extensions. If the argument contains any path delimiter
        characters, the argument will be interpreted as PATH/BASE_RECORD.
        Both relative and absolute paths are accepted. If the `pn_dir`
        parameter is set, this parameter should contain just the base
        record name, and the files will be searched for remotely.
        Otherwise, the data files will be searched for in the local path.
    extension : str
        The annotation file extension, for example, 'atr'.
    pn_dir : str, optional
        Option used to stream data from Physionet. The Physionet
        database directory from which to find the required record files.
        eg. For record '100' in 'http://physionet.org/content/mitdb'
        pn_dir='mitdb'.
    return_df : bool, optional
        Whether to return a Pandas dataframe (True) or just print the output
        (False).
    start_range : float, int, optional
        Set the measurement window relative to the selected annotations. Negative
        values correspond to offsets that precede the annotations. The default
        is -0.05 seconds. Each end of the window is rounded to the nearest
        sample, with ties rounded up.
    stop_range : float, int, optional
        Set the measurement window relative to the selected annotations. Negative
        values correspond to offsets that precede the annotations. The default
        is 0.05 seconds. The offset at `stop_range` itself is excluded, so a
        window of -0.05 to 0.05 seconds at 360 Hz has 36 offsets.
    ann_type : list[str], str, optional
        The default, 'all', selects all QRS annotations. A symbol or list of
        symbols replaces this default. For example, 't' selects T-wave peaks
        and ['N', 't'] selects both normal beats and T-wave peaks.
    start_time : float, int, optional
        Include annotations at or after this time in seconds (default 0).
        Time limits are rounded to the nearest sample, with ties rounded up.
    stop_time : float, int, optional
        Exclude annotations at or after this time in seconds. The default
        of -1 includes annotations through the end of the record.
    verbose : bool, optional
        Whether to print the headers (True) or not (False).

    Returns
    -------
    N/A : Pandas dataframe
        If `return_df` is set to True, return a Pandas dataframe representing
        the output from the original WFDB package. This is the same content as
        if `return_df` were set to False, just in dataframe form.

    """
    if start_range >= stop_range:
        raise Exception("`start_range` must be less than `stop_range`")
    if start_time == stop_time:
        raise Exception("`start_time` must be different than `stop_time`")
    if (stop_time != -1) and (start_time >= stop_time):
        raise Exception("`start_time` must be less than `stop_time`")
    if start_time < 0:
        raise Exception("`start_time` must be at least 0")
    if (stop_time != -1) and (stop_time <= 0):
        raise Exception("`stop_time` must be at least greater than 0")

    if (pn_dir is not None) and ("." not in pn_dir):
        dir_list = pn_dir.split("/")
        pn_dir = posixpath.join(
            dir_list[0], download.get_version(dir_list[0]), *dir_list[1:]
        )

    rec = rdrecord(record_name, pn_dir=pn_dir, physical=False)
    use_qrs = ann_type == "all"
    ann = annotation.rdann(
        record_name,
        extension,
        pn_dir=pn_dir,
        return_label_elements=["label_store" if use_qrs else "symbol"],
    )

    if use_qrs:
        # is_qrs is indexed by WFDB code, not position in the symbol table.
        selected = np.isin(ann.label_store, np.flatnonzero(annotation.is_qrs))
    else:
        selected = np.isin(ann.symbol, ann_type)

    # Match WFDB sigavg's inclusive -f and exclusive -t sample limits.
    selected &= ann.sample >= int(start_time * ann.fs + 0.5)
    if stop_time != -1:
        selected &= ann.sample < int(stop_time * ann.fs + 0.5)

    # The window's offsets from the annotation, in samples. Rounding each end
    # to the nearest sample here, instead of stepping through floating-point
    # times, keeps the window from depending on rounding error: built from
    # times, the default window gained an extra offset at 360 Hz and lost
    # none at 250 Hz. The last offset is excluded, as in sigavg's output.
    first = int(np.floor(start_range * rec.fs + 0.5))
    last = int(np.floor(stop_range * rec.fs + 0.5))
    if first >= last:
        raise Exception(
            "The window from `start_range` to `stop_range` is shorter than "
            "one sample of the record"
        )
    indices = np.arange(first, last, dtype=np.int64)
    times = indices / rec.fs

    samples = ann.sample[selected]
    n_beats = len(samples)
    baseline = np.array(rec.baseline)
    initial_sig_avgs = np.zeros((times.shape[0], rec.n_sig))

    # Add up all beats for one window position at a time.
    for c, i in enumerate(indices):
        positions = samples + i
        # A negative NumPy index wraps to the end of the record.
        # Pad in digital units so calibration yields physical zero.
        inside = (positions >= 0) & (positions < rec.sig_len)
        initial_sig_avgs[c] = rec.d_signal[positions[inside]].sum(axis=0)
        initial_sig_avgs[c] += np.count_nonzero(~inside) * baseline

    if n_beats < 1:
        raise Exception("No beats found")

    if verbose and not return_df:
        print(f"# Average of {n_beats} beats:")
        s = "{:>14}" * rec.n_sig
        print(f"#        Time{s.format(*rec.sig_name)}")
        print(f"#         sec{s.format(*rec.units)}")

    final_sig_avgs = []
    for i, time in enumerate(times):
        sig_avgs = []
        for j in range(rec.n_sig):
            temp_sig_avg = initial_sig_avgs[i][j] / n_beats
            temp_sig_avg -= rec.baseline[j]
            temp_sig_avg /= rec.adc_gain[j]
            sig_avgs.append(round(temp_sig_avg, 5))
        final_sig_avgs.append(sig_avgs)

    df = pd.DataFrame(final_sig_avgs, columns=rec.sig_name)
    df.insert(0, "Time", np.around(times, decimals=5))
    if return_df:
        return df
    else:
        print(df.to_string(index=False, header=False, col_space=13))
