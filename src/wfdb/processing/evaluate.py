import warnings as _warnings
from multiprocessing import Pool, cpu_count

import numpy as np

from wfdb._optional import import_optional
from wfdb.io.annotation import is_qrs as _is_qrs
from wfdb.io.annotation import rdann
from wfdb.io.download import get_record_list
from wfdb.io.record import rdsamp


def _sample_difference(reference, test):
    # Widen integer scalars before subtracting, without truncating float inputs.
    if isinstance(reference, np.integer):
        reference = int(reference)
    if isinstance(test, np.integer):
        test = int(test)
    return reference - test


class Comparator:
    """The class to implement and hold comparisons between two sets of annotations.

    See methods `compare`, `print_summary` and `plot`.

    Attributes
    ----------
    ref_sample : ndarray
        An array of the reference sample locations.
    test_sample : ndarray
        An array of the comparison sample locations.
    window_width : int
        The width of the window.
    signal : 1d numpy array, optional
        The signal array the annotation samples are labelling. Only used
        for plotting.

    Examples
    --------
    >>> import wfdb
    >>> from wfdb import processing

    >>> record = wfdb.read_record("physionet://mitdb/1.0.0/100",
    ...                           layout="uniform", channels=[0], stop=10000)
    >>> signal = record.signals.values[:, 0]
    >>> fs = record.metadata.fs
    >>> ann_ref = wfdb.read_annotations("physionet://mitdb/1.0.0/100.atr",
    ...                                 stop=10000)
    >>> xqrs = processing.XQRS(signal=signal, fs=fs)
    >>> xqrs.detect(verbose=False)

    >>> comparator = processing.Comparator(ann_ref.sample[1:],
    ...                                    xqrs.qrs_indices,
    ...                                    int(0.1 * fs),
    ...                                    signal)
    >>> comparator.compare()
    >>> comparator.print_summary()
    35 reference annotations, 34 test annotations
    <BLANKLINE>
    True Positives (matched samples): 34
    False Positives (unmatched test samples): 0
    False Negatives (unmatched reference samples): 1
    <BLANKLINE>
    Sensitivity: 0.9714 (34/35)
    Positive Predictivity: 1.0000 (34/34)
    >>> comparator.plot()

    """

    def __init__(self, ref_sample, test_sample, window_width, signal=None):
        # Compare adjacent values directly: subtraction can overflow integer dtypes.
        if np.any(np.less(ref_sample[1:], ref_sample[:-1])) or np.any(
            np.less(test_sample[1:], test_sample[:-1])
        ):
            raise ValueError("The sample locations must be monotonically increasing")

        self.ref_sample = ref_sample
        self.test_sample = test_sample
        self.n_ref = len(ref_sample)
        self.n_test = len(test_sample)
        self.window_width = window_width

        # The matching test sample number for each reference annotation.
        # -1 for indices with no match
        self.matching_sample_nums = np.full(self.n_ref, -1, dtype="int")

        self.signal = signal
        # TODO: rdann return annotations.where

    def _calc_stats(self):
        """Calculate performance statistics after the annotation sets are compared.

        Parameters
        ----------
        N/A

        Returns
        -------
        N/A

        Example:
        -------------------
         ref=500  test=480
        {  30 { 470 } 10  }
        -------------------

        tp = 470
        fp = 10
        fn = 30

        sensitivity = 470 / 500
        positive_predictivity = 470 / 480

        """
        # Reference annotation indices that were detected
        self.matched_ref_inds = np.where(self.matching_sample_nums != -1)[0]
        # Reference annotation indices that were missed
        self.unmatched_ref_inds = np.where(self.matching_sample_nums == -1)[0]
        # Test annotation indices that were matched to a reference annotation
        self.matched_test_inds = self.matching_sample_nums[
            self.matching_sample_nums != -1
        ]
        # Test annotation indices that were unmatched to a reference annotation
        self.unmatched_test_inds = np.setdiff1d(
            np.arange(self.n_test),
            self.matched_test_inds,
            assume_unique=True,
        )

        # Sample numbers that were matched and unmatched
        self.matched_ref_sample = self.ref_sample[self.matched_ref_inds]
        self.unmatched_ref_sample = self.ref_sample[self.unmatched_ref_inds]
        self.matched_test_sample = self.test_sample[self.matched_test_inds]
        self.unmatched_test_sample = self.test_sample[self.unmatched_test_inds]

        # True positives = matched reference samples
        self.tp = len(self.matched_ref_inds)
        # False positives = extra test samples not matched
        self.fp = self.n_test - self.tp
        # False negatives = undetected reference samples
        self.fn = self.n_ref - self.tp
        # No tn attribute

        denom_sens = self.tp + self.fn
        self.sensitivity = (
            float(self.tp) / denom_sens if denom_sens > 0 else float("nan")
        )
        self.positive_predictivity = (
            float(self.tp) / self.n_test if self.n_test > 0 else float("nan")
        )

    def _try_match_nearest(self):
        # Nonnegative signed samples allow differences in either direction
        # without overflow. Keep the scalar arithmetic for other inputs.
        ref = np.asarray(self.ref_sample)
        test = np.asarray(self.test_sample)
        if (
            ref.dtype.kind != "i"
            or test.dtype.kind != "i"
            or not isinstance(self.window_width, (int, np.signedinteger))
            or ref[0] < 0
            or test[0] < 0
        ):
            return False

        gaps = np.diff(test)
        if np.any(gaps == 0):
            # Equal sample locations can be matched separately in order.
            return False

        # Each midpoint is the last integer sample closer to the earlier
        # detection or tied with it. Subtract before adding to avoid overflow.
        midpoints = test[:-1] + gaps // 2
        closest = np.searchsorted(midpoints, ref)
        distance = np.abs(ref - test[closest])
        within = distance < self.window_width

        # Nearest indices are nondecreasing, so references competing for
        # the same detection are consecutive.
        shared = np.flatnonzero(
            (closest[:-1] == closest[1:]) & within[:-1] & within[1:]
        )
        if shared.size:
            # Leave chains of competing references to the ordered matcher.
            if np.any(np.diff(shared) == 1):
                return False

            # If the earlier reference wins (including ties), the later one
            # can try the next detection. Otherwise the earlier one can try
            # the previous detection. A possible second choice needs the
            # ordered matcher, as it may affect other assignments.
            earlier_wins = distance[shared] <= distance[shared + 1]
            loser = shared + earlier_wins
            other = closest[loser] + np.where(earlier_wins, 1, -1)
            exists = (other >= 0) & (other < self.n_test)
            if np.any(
                np.abs(ref[loser[exists]] - test[other[exists]]) < self.window_width
            ):
                return False
            within[loser] = False

        self.matching_sample_nums[within] = closest[within]
        return True

    def compare(self):
        """Main comparison function.

        Note: Make sure to be able to handle these ref/test scenarios:

        Parameters
        ----------
        N/A

        Returns
        -------
        N/A

        Notes
        -----
        A:
        o----o---o---o
        x-------x----x

        B:
        o----o-----o---o
        x--------x--x--x

        C:
        o------o-----o---o
        x-x--------x--x--x

        D:
        o------o-----o---o
        x-x--------x-----x

        """
        if self.n_ref and self.n_test and self._try_match_nearest():
            self._calc_stats()
            return

        test_samp_num = 0
        ref_samp_num = 0
        # The last test annotation that was matched. Test annotations are
        # matched in increasing order, so none up to this one can be reused.
        last_matched_test_num = -1

        # Iterate through the reference sample numbers
        while ref_samp_num < self.n_ref and test_samp_num < self.n_test:
            # Get the closest testing sample number for this reference sample
            closest_samp_num, smallest_samp_diff = self._get_closest_samp_num(
                ref_samp_num, test_samp_num
            )
            # Get the closest testing sample number for the next reference
            # sample. This doesn't need to be called for the last index.
            if ref_samp_num < self.n_ref - 1:
                (
                    closest_samp_num_next,
                    smallest_samp_diff_next,
                ) = self._get_closest_samp_num(ref_samp_num + 1, test_samp_num)
            else:
                # Set non-matching value if there is no next reference sample
                # to compete for the test sample
                closest_samp_num_next = -1

            # Found a contested test sample number. Decide which
            # reference sample it belongs to. If the sample is closer to
            # the next reference sample, leave it to the next reference
            # sample and label this reference sample as unmatched.
            if (
                closest_samp_num == closest_samp_num_next
                and smallest_samp_diff_next < smallest_samp_diff
            ):
                # Get the next closest sample for this reference sample,
                # if not already assigned to a previous sample.
                # It will be the previous testing sample number in any
                # possible case (scenario D below), or nothing.
                if closest_samp_num - 1 > last_matched_test_num:
                    # The previous test annotation is inspected
                    closest_samp_num = closest_samp_num - 1
                    smallest_samp_diff = abs(
                        _sample_difference(
                            self.ref_sample[ref_samp_num],
                            self.test_sample[closest_samp_num],
                        )
                    )
                    # Assign the reference-test pair if close enough
                    if smallest_samp_diff < self.window_width:
                        self.matching_sample_nums[ref_samp_num] = closest_samp_num
                        last_matched_test_num = closest_samp_num
                    # Set the starting test sample number to inspect
                    # for the next reference sample.
                    test_samp_num = closest_samp_num + 1

                # Otherwise there is no matching test annotation

            # If there is no clash, or the contested test sample is
            # closer to the current reference, keep the test sample
            # for this reference sample.
            else:
                test_samp_num = closest_samp_num + 1
                if smallest_samp_diff < self.window_width:
                    self.matching_sample_nums[ref_samp_num] = closest_samp_num
                    last_matched_test_num = closest_samp_num
                else:
                    # A test annotation beyond the window can still match later,
                    # even if the next reference is at the same sample as this one.
                    ref = self.ref_sample[ref_samp_num]
                    test = self.test_sample[closest_samp_num]
                    if _sample_difference(ref, test) < 0:
                        test_samp_num = closest_samp_num

            ref_samp_num += 1

        self._calc_stats()

    def _get_closest_samp_num(self, ref_samp_num, start_test_samp_num):
        """Return the closest test sample number for a reference sample number.

        Limit the search from start_test_samp_num.

        Parameters
        ----------
        ref_samp_num : int
            The desired reference sample number to get the closest result.
        start_test_samp_num
            The desired testing reference sample number to get the
            closest result.

        Returns
        -------
        closest_samp_num : int
            The closest sample number to the reference sample number.
        smallest_samp_diff : int
            The smallest difference between the reference sample and
            the testing sample.

        """
        if start_test_samp_num >= self.n_test:
            raise ValueError("Invalid starting test sample number.")

        ref_samp = self.ref_sample[ref_samp_num]
        test_samp = self.test_sample[start_test_samp_num]
        samp_diff = _sample_difference(ref_samp, test_samp)

        # Initialize running parameters
        closest_samp_num = start_test_samp_num
        smallest_samp_diff = abs(samp_diff)

        # Iterate through the testing samples
        for test_samp_num in range(start_test_samp_num, self.n_test):
            test_samp = self.test_sample[test_samp_num]
            samp_diff = _sample_difference(ref_samp, test_samp)
            abs_samp_diff = abs(samp_diff)

            # Found a better match
            if abs_samp_diff < smallest_samp_diff:
                closest_samp_num = test_samp_num
                smallest_samp_diff = abs_samp_diff

            # Stop iterating when the ref sample is first passed or reached
            if samp_diff <= 0:
                break

        return closest_samp_num, smallest_samp_diff

    def print_summary(self):
        """Print summary metrics of the annotation comparisons.

        Parameters
        ----------
        N/A

        Returns
        -------
        N/A

        """
        if not hasattr(self, "sensitivity"):
            self._calc_stats()

        print(
            "%d reference annotations, %d test annotations\n"
            % (self.n_ref, self.n_test)
        )
        print("True Positives (matched samples): %d" % self.tp)
        print("False Positives (unmatched test samples): %d" % self.fp)
        print("False Negatives (unmatched reference samples): %d\n" % self.fn)

        print("Sensitivity: %.4f (%d/%d)" % (self.sensitivity, self.tp, self.n_ref))
        print(
            "Positive Predictivity: %.4f (%d/%d)"
            % (self.positive_predictivity, self.tp, self.n_test)
        )

    def plot(self, sig_style="", title=None, figsize=None, return_fig=False):
        """Plot the comparison of two annotation sets, possibly overlaid on the signal.

        Parameters
        ----------
        sig_style : str, optional
            The matplotlib style of the signal
        title : str, optional
            The title of the plot
        figsize: tuple, optional
            Tuple pair specifying the width, and height of the figure.
            It is the'figsize' argument passed into matplotlib.pyplot's
            `figure` function.
        return_fig : bool, optional
            Whether the figure is to be returned as an output argument.

        Returns
        -------
        fig : matplotlib figure object
            The figure information for the plot.
        ax : matplotlib axes object
            The axes information for the plot.

        """
        plt = import_optional("matplotlib.pyplot", "plot", "Plotting")

        fig = plt.figure(figsize=figsize)
        ax = fig.add_subplot(1, 1, 1)

        legend = [
            "Signal",
            "Matched Reference Annotations (%d/%d)" % (self.tp, self.n_ref),
            "Unmatched Reference Annotations (%d/%d)" % (self.fn, self.n_ref),
            "Matched Test Annotations (%d/%d)" % (self.tp, self.n_test),
            "Unmatched Test Annotations (%d/%d)" % (self.fp, self.n_test),
        ]

        # Plot the signal if any
        if self.signal is not None:
            ax.plot(self.signal, sig_style)

            # Plot reference annotations
            ax.plot(
                self.matched_ref_sample,
                self.signal[self.matched_ref_sample],
                "ko",
            )
            ax.plot(
                self.unmatched_ref_sample,
                self.signal[self.unmatched_ref_sample],
                "ko",
                fillstyle="none",
            )
            # Plot test annotations
            ax.plot(
                self.matched_test_sample,
                self.signal[self.matched_test_sample],
                "g+",
            )
            ax.plot(
                self.unmatched_test_sample,
                self.signal[self.unmatched_test_sample],
                "rx",
            )

            ax.legend(legend)

        # Just plot annotations
        else:
            # Plot reference annotations
            ax.plot(self.matched_ref_sample, np.ones(self.tp), "ko")
            ax.plot(
                self.unmatched_ref_sample,
                np.ones(self.fn),
                "ko",
                fillstyle="none",
            )
            # Plot test annotations
            ax.plot(self.matched_test_sample, 0.5 * np.ones(self.tp), "g+")
            ax.plot(self.unmatched_test_sample, 0.5 * np.ones(self.fp), "rx")
            ax.legend(legend[1:])

        if title:
            ax.set_title(title)

        ax.set_xlabel("time/sample")

        fig.show()

        if return_fig:
            return fig, ax


def __getattr__(name):
    # The legacy spelling still resolves, including in old pickles, with a
    # deprecation warning.
    if name == "Comparitor":
        _warnings.warn(
            "Comparitor is deprecated; use Comparator instead (see the migration "
            "guide). The legacy name will be removed in a future major release.",
            DeprecationWarning,
            stacklevel=2,
        )
        return Comparator
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def compare_annotations(ref_sample, test_sample, window_width, signal=None):
    """Compare reference annotation locations against test locations.

    See the Comparator class docstring for more information.

    Parameters
    ----------
    ref_sample : 1d numpy array
        Array of reference sample locations.
    test_sample : 1d numpy array
        Array of test sample locations to compare.
    window_width : int
        The maximum absolute difference in sample numbers that is
        permitted for matching annotations.
    signal : 1d numpy array, optional
        The original signal of the two annotations. Only used for
        plotting.

    Returns
    -------
    comparator : Comparator object
        Object containing parameters about the two sets of annotations.

    Examples
    --------
    >>> import wfdb
    >>> from wfdb import processing

    >>> record = wfdb.read_record("physionet://mitdb/1.0.0/100",
    ...                           layout="uniform", channels=[0], stop=10000)
    >>> signal = record.signals.values[:, 0]
    >>> fs = record.metadata.fs
    >>> ann_ref = wfdb.read_annotations("physionet://mitdb/1.0.0/100.atr",
    ...                                 stop=10000)
    >>> xqrs = processing.XQRS(signal=signal, fs=fs)
    >>> xqrs.detect(verbose=False)

    >>> comparator = processing.compare_annotations(ann_ref.sample[1:],
    ...                                             xqrs.qrs_indices,
    ...                                             int(0.1 * fs),
    ...                                             signal)
    >>> comparator.plot()

    """
    comparator = Comparator(
        ref_sample=ref_sample,
        test_sample=test_sample,
        window_width=window_width,
        signal=signal,
    )
    comparator.compare()

    return comparator


def benchmark_mitdb(detector, verbose=False, print_results=False):
    """Benchmark a QRS detector against mitdb's records.

    Parameters
    ----------
    detector : function
        The detector function.
    verbose : bool, optional
        The verbose option of the detector function.
    print_results : bool, optional
        Whether to print the overall performance, and the results for
        each record.

    Returns
    -------
    comparators : dictionary
        Dictionary of Comparator objects run on the records, keyed on
        the record names.
    sensitivity : float
        Mean sensitivity across records.
    positive_predictivity : float
        Mean positive predictivity across records.

    Notes
    -----
    Only annotations classified as QRS complexes by WFDB are used as
    reference beats. These include ventricular flutter waves (``!``).
    Rhythm changes, noise markers and notes are excluded.

    For ANSI/AAMI EC57 beat-by-beat statistics, use :func:`bxb_record`,
    which excludes episodes of ventricular flutter or fibrillation marked
    by ``[`` and ``]``.

    Examples
    --------
    >>> from wfdb.processing import benchmark_mitdb, xqrs_detect

    >>> comparators, sensitivity, ppv = benchmark_mitdb(xqrs_detect)

    """
    # TODO: Allow keyword arguments for the detector.
    record_list = get_record_list("mitdb")
    n_records = len(record_list)

    # Function arguments for starmap
    args = zip(record_list, n_records * [detector], n_records * [verbose])

    # Run detector and compare against reference annotations for all
    # records
    with Pool(max(cpu_count() - 1, 1)) as p:
        comparators = p.starmap(benchmark_mitdb_record, args)

    # Calculate aggregate stats
    sensitivity = np.mean([c.sensitivity for c in comparators])
    positive_predictivity = np.mean([c.positive_predictivity for c in comparators])

    comparators = dict(zip(record_list, comparators))

    print("Benchmark complete")

    if print_results:
        print(
            "\nOverall MITDB Performance - Sensitivity: %.4f, Positive Predictivity: %.4f\n"
            % (sensitivity, positive_predictivity)
        )
        for record_name in record_list:
            print("Record %s:" % record_name)
            comparators[record_name].print_summary()
            print("\n\n")

    return comparators, sensitivity, positive_predictivity


def benchmark_mitdb_record(rec, detector, verbose):
    """Benchmark a single mitdb record.

    Parameters
    ----------
    rec : str
        The mitdb record to be benchmarked.
    detector : function
        The detector function.
    verbose : bool
        Whether to print the record names (True) or not (False).

    Returns
    -------
    comparator : Comparator object
        Object containing parameters about the two sets of annotations.

    """
    sig, fields = rdsamp(rec, pn_dir="mitdb", channels=[0])
    ann_ref = rdann(
        rec, pn_dir="mitdb", extension="atr", return_label_elements=["label_store"]
    )
    qrs_mask = np.isin(ann_ref.label_store, np.flatnonzero(_is_qrs))

    qrs_inds = detector(sig=sig[:, 0], fs=fields["fs"], verbose=verbose)

    comparator = compare_annotations(
        ref_sample=ann_ref.sample[qrs_mask],
        test_sample=qrs_inds,
        window_width=int(0.1 * fields["fs"]),
    )
    if verbose:
        print("Finished record %s" % rec)
    return comparator


# Star imports keep providing the legacy name, which warns through
# __getattr__ when it is imported that way.
__all__ = [name for name in dict(globals()) if not name.startswith("_")]
__all__.append("Comparitor")
