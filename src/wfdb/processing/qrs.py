import copy

import numpy as np
from scipy import signal
from scipy.ndimage import minimum_filter1d

from wfdb.io.record import Record
from wfdb.processing._api_aliases import keyword_alias
from wfdb.processing.basic import get_filter_gain, normalize
from wfdb.processing.peaks import find_local_peaks


class XQRS:
    """The QRS detector class for the XQRS algorithm.

    The `XQRS.Conf` class is the configuration class that stores initial parameters for
    the detection. The `XQRS.detect` method runs the detection algorithm.

    The process works as follows:

    - Load the signal and configuration parameters.
    - Bandpass filter the signal between 5 and 20 Hz, to get the
      filtered signal.
    - Apply moving wave integration (MWI) with a Ricker
      (Mexican hat) wavelet onto the filtered signal, and save the
      square of the integrated signal.
    - Conduct learning if specified, to initialize running
      parameters of noise and QRS amplitudes, the QRS detection
      threshold, and recent R-R intervals. If learning is unspecified
      or fails, use default parameters. See the docstring for the
      `_learn_init_params` method of this class for details.
    - Run the main detection. Iterate through the local maxima of
      the MWI signal. For each local maxima:

      - Check if it is a QRS complex. To be classified as a QRS,
        it must come after the refractory period, cross the QRS
        detection threshold, and not be classified as a T-wave
        if it comes close enough to the previous QRS. If
        successfully classified, update running detection
        threshold and heart rate parameters.
      - If not a QRS, classify it as a noise peak and update
        running parameters.
      - Before continuing to the next local maxima, if no QRS
        was detected within 1.66 times the recent R-R interval,
        perform backsearch QRS detection. This checks previous
        peaks using a lower QRS detection threshold.

    Attributes
    ----------
    sig : 1d ndarray
        The input ECG signal to apply the QRS detection on.
        The constructor also accepts this as ``signal``.
    signal : 1d ndarray
        Readable alias for ``sig``; both names refer to the same input array.
    fs : int, float
        The sampling frequency of the input signal.
    conf : XQRS.Conf object, optional
        The configuration object specifying signal configuration
        parameters. See the docstring of the XQRS.Conf class.
    qrs_indices : ndarray
        Detected QRS locations after ``detect`` runs. Alias for ``qrs_inds``.

    Examples
    --------
    >>> import wfdb
    >>> from wfdb import processing

    >>> record = wfdb.read_record("physionet://mitdb/1.0.0/100",
    ...                           layout="uniform", channels=[0], stop=10000)
    >>> signal = record.signals.values[:, 0]
    >>> xqrs = processing.XQRS(signal=signal, fs=record.metadata.fs)
    >>> xqrs.detect(verbose=False)

    >>> wfdb.plot_items(signal=signal, ann_samp=[xqrs.qrs_indices])

    """

    @keyword_alias("sig", "signal")
    def __init__(self, sig, fs, conf=None):
        if sig.ndim != 1:
            raise ValueError("sig must be a 1d numpy array")
        self.sig = sig
        self.fs = fs
        self.sig_len = len(sig)
        self.conf = conf or XQRS.Conf()
        self._set_conf()

    @property
    def qrs_indices(self):
        """Return detected QRS indices, also available as ``qrs_inds``."""
        return self.qrs_inds

    @qrs_indices.setter
    def qrs_indices(self, value):
        self.qrs_inds = value

    @property
    def signal(self):
        """Return the input ECG array, also available as ``sig``."""
        return self.sig

    @signal.setter
    def signal(self, value):
        self.sig = value

    class Conf:
        """Initial signal configuration object for this QRS detector.

        Attributes
        ----------
        hr_init : int, float, optional
            Initial heart rate in beats per minute. Used for calculating
            recent R-R intervals.
        hr_max : int, float, optional
            Hard maximum heart rate between two beats, in beats per
            minute. Used for refractory period.
        hr_min : int, float, optional
            Hard minimum heart rate between two beats, in beats per
            minute. Used for calculating recent R-R intervals.
        qrs_width : int, float, optional
            Expected QRS width in seconds. Used for filter widths
            indirect refractory period.
        qrs_thr_init : int, float, optional
            Initial QRS detection threshold in mV. Use when learning
            is False, or learning fails.
        qrs_thr_min : int, float, string, optional
            Hard minimum detection threshold of QRS wave. Leave as 0
            for no minimum.
        ref_period : int, float, optional
            The QRS refractory period.
        t_inspect_period : int, float, optional
            The period below which a potential QRS complex is inspected to
            see if it is a T-wave. Leave as 0 for no T-wave inspection.

        """

        def __init__(
            self,
            hr_init=75,
            hr_max=200,
            hr_min=25,
            qrs_width=0.1,
            qrs_thr_init=0.13,
            qrs_thr_min=0,
            ref_period=0.2,
            t_inspect_period=0,
        ):
            if hr_min < 0:
                raise ValueError("'hr_min' must be >= 0")

            if not hr_min < hr_init < hr_max:
                raise ValueError("'hr_min' < 'hr_init' < 'hr_max' must be True")

            if qrs_thr_init < qrs_thr_min:
                raise ValueError("qrs_thr_min must be <= qrs_thr_init")

            self.hr_init = hr_init
            self.hr_max = hr_max
            self.hr_min = hr_min
            self.qrs_width = qrs_width
            self.qrs_radius = self.qrs_width / 2
            self.qrs_thr_init = qrs_thr_init
            self.qrs_thr_min = qrs_thr_min
            self.ref_period = ref_period
            self.t_inspect_period = t_inspect_period

    def _set_conf(self):
        """Set configuration parameters from the Conf object into the detector object.

        Time values are converted to samples, and amplitude values are in mV.

        Parameters
        ----------
        N/A

        Returns
        -------
        N/A

        """
        self.rr_init = 60 * self.fs / self.conf.hr_init
        self.rr_max = 60 * self.fs / self.conf.hr_min
        self.rr_min = 60 * self.fs / self.conf.hr_max

        # Note: if qrs_width is odd, qrs_width == qrs_radius*2 + 1
        self.qrs_width = int(self.conf.qrs_width * self.fs)
        self.qrs_radius = int(self.conf.qrs_radius * self.fs)

        self.qrs_thr_init = self.conf.qrs_thr_init
        self.qrs_thr_min = self.conf.qrs_thr_min

        self.ref_period = int(self.conf.ref_period * self.fs)
        self.t_inspect_period = int(self.conf.t_inspect_period * self.fs)

    def _bandpass(self, fc_low=5, fc_high=20):
        """Apply a bandpass filter onto the signal, and save the filtered signal.

        Parameters
        ----------
        fc_low : int, float
            The low frequency cutoff for the filter.
        fc_high : int, float
            The high frequency cutoff for the filter.

        Returns
        -------
        N/A

        """
        self.fc_low = fc_low
        self.fc_high = fc_high

        b, a = signal.butter(
            2,
            [float(fc_low) * 2 / self.fs, float(fc_high) * 2 / self.fs],
            "pass",
        )
        sig = self.sig[self.sampfrom : self.sampto]

        # Both filtfilt calls need more samples than their default padding.
        # The integration wavelet has one tap per sample of the QRS width.
        min_samples = 3 * max(len(a), len(b), self.qrs_width) + 1
        if len(sig) < min_samples:
            raise ValueError(
                f"XQRS needs at least {min_samples} samples for filtering, "
                f"but the selected range has {len(sig)}."
            )

        # A single NaN would spread to the whole filtered signal, so draw a line
        # across missing samples first.
        missing = np.isnan(sig)
        self._in_gap = None
        if missing.any():
            # Samples with nothing but missing samples within `qrs_radius`
            self._in_gap = minimum_filter1d(missing, 2 * self.qrs_radius + 1)
            sig = sig.copy()
            sig[missing] = np.interp(
                np.flatnonzero(missing), np.flatnonzero(~missing), sig[~missing]
            )

        self.sig_f = signal.filtfilt(b, a, sig, axis=0)
        # Save the passband gain (squared because filtfilt filters twice)
        self.filter_gain = (
            get_filter_gain(b, a, np.mean([fc_low, fc_high]), self.fs) ** 2
        )

    def _find_peaks(self, sig):
        """Find the local peaks of a filtered signal, except those in a gap.

        The filtered signal is not exactly zero in a gap. The detection threshold
        falls while no beats are found, so what is left would become beats.

        Parameters
        ----------
        sig : ndarray
            The filtered or integrated signal.

        Returns
        -------
        ndarray
            The indices of the local peaks.

        """
        peak_inds = find_local_peaks(sig, radius=self.qrs_radius)
        if self._in_gap is not None:
            peak_inds = peak_inds[~self._in_gap[peak_inds]]
        return peak_inds

    def _mwi(self):
        """Apply moving wave integration (MWI) with a Ricker (Mexican hat) wavelet.

        The wavelet is applied onto the filtered signal, and the square of the
        integrated signal is saved. The length of the wavelet is equal to the QRS
        width. Its width parameter is 4 samples, or 16 ms at sampling frequencies
        below 250 Hz, where 4 samples would pass T waves as well as QRS complexes.
        After integration, find all local peaks in the MWI signal.

        Parameters
        ----------
        N/A

        Returns
        -------
        N/A

        """
        wavelet_filter = ricker(self.qrs_width, min(4, 0.016 * self.fs))

        self.sig_i = signal.filtfilt(wavelet_filter, [1], self.sig_f, axis=0) ** 2

        # Save the MWI gain (squared because filtfilt filters twice) and the
        # total gain from raw to MWI, before the MWI signal is squared
        self.mwi_gain = (
            get_filter_gain(
                wavelet_filter,
                [1],
                np.mean([self.fc_low, self.fc_high]),
                self.fs,
            )
            ** 2
        )
        self.transform_gain = self.filter_gain * self.mwi_gain
        self.peak_inds_i = self._find_peaks(self.sig_i)
        self.n_peaks_i = len(self.peak_inds_i)

    def _mv_to_mwi(self, amplitude):
        """Convert an ECG amplitude in mV to the scale of the squared MWI signal.

        Parameters
        ----------
        amplitude : int, float
            The amplitude in mV.

        Returns
        -------
        float
            The amplitude in the units of the MWI signal.

        """
        return (amplitude * self.transform_gain) ** 2

    def _learn_init_params(self, n_calib_beats=8):
        """Find consecutive beats and use them to initialize the detector.

        The following parameters are initialized:

        - recent QRS amplitude
        - recent noise amplitude
        - recent R-R interval
        - QRS detection threshold

        The learning works as follows:
        - Find all local maxima (largest sample within `qrs_radius`
          samples) of the filtered signal.
        - Inspect the local maxima until `n_calib_beats` beats are found.
          Correlate each filtered signal segment with a Ricker wavelet whose
          width scales with the expected QRS duration. If the narrow wavelet
          finds too few beats, try a slightly broader one. A correlation
          above 0.6 classifies the peak as a beat.
        - Use the beats to initialize the previously described
          parameters.
        - If the system fails to find enough beats, the default
          parameters will be used instead. See the docstring of
          `XQRS._set_default_init_params` for details.

        Parameters
        ----------
        n_calib_beats : int, optional
            Number of calibration beats to detect for learning

        Returns
        -------
        N/A

        """
        if self.verbose:
            print("Learning initial signal parameters...")

        # Find the local peaks of the signal.
        peak_inds_f = self._find_peaks(self.sig_f)

        # Peak indices are relative to the filtered window, not the full signal.
        peak_inds_f = peak_inds_f[
            (peak_inds_f > self.qrs_width)
            & (peak_inds_f <= len(self.sig_f) - self.qrs_width)
        ]

        if not peak_inds_f.size:
            if self.verbose:
                print("Failed to find %d beats during learning." % n_calib_beats)
            self._set_default_init_params()
            return

        # Preserve the old four-sample wavelet at lower sample rates. At
        # higher rates, scale with QRS duration. If the first width finds too
        # few beats, retry with a slightly broader wavelet.
        for width in (max(4, self.qrs_width / 9), max(4.5, self.qrs_width / 8)):
            ricker_wavelet = ricker(self.qrs_radius * 2, width)
            last_qrs_ind = -self.rr_max
            qrs_inds = []
            qrs_amps = []
            noise_amps = []

            # Only inspect peaks with a full QRS segment on either side.
            for i in peak_inds_f:
                # Question: should the signal be squared for inverse QRS?
                sig_segment = normalize(
                    self.sig_f[i - self.qrs_radius : i + self.qrs_radius]
                )
                xcorr = np.correlate(sig_segment, ricker_wavelet)[0]

                if xcorr > 0.6 and i - last_qrs_ind > self.rr_min:
                    last_qrs_ind = i
                    qrs_inds.append(i)
                    qrs_amps.append(self.sig_i[i])
                else:
                    noise_amps.append(self.sig_i[i])

                if len(qrs_inds) == n_calib_beats:
                    break
            if len(qrs_inds) == n_calib_beats:
                break

        # Found enough calibration beats to initialize parameters
        if len(qrs_inds) == n_calib_beats:
            if self.verbose:
                print(
                    "Found %d beats during learning." % n_calib_beats
                    + " Initializing using learned parameters"
                )

            # QRS amplitude is most important.
            qrs_amp = np.mean(qrs_amps)

            # Set noise amplitude if found
            if noise_amps:
                noise_amp = np.mean(noise_amps)
            else:
                # Set default of 1/10 of QRS amplitude
                noise_amp = qrs_amp / 10

            # Get R-R intervals of consecutive beats, if any.
            rr_intervals = np.diff(qrs_inds)
            rr_intervals = rr_intervals[rr_intervals < self.rr_max]
            if rr_intervals.any():
                rr_recent = np.mean(rr_intervals)
            else:
                rr_recent = self.rr_init

            # If an early QRS was detected, set last_qrs_ind so that it can be
            # picked up.
            last_qrs_ind = min(0, qrs_inds[0] - self.rr_min - 1)

            self._set_init_params(
                qrs_amp_recent=qrs_amp,
                noise_amp_recent=noise_amp,
                rr_recent=rr_recent,
                last_qrs_ind=last_qrs_ind,
            )
            self.learned_init_params = True

        # Failed to find enough calibration beats. Use default values.
        else:
            if self.verbose:
                print("Failed to find %d beats during learning." % n_calib_beats)

            self._set_default_init_params()

    def _set_init_params(
        self, qrs_amp_recent, noise_amp_recent, rr_recent, last_qrs_ind
    ):
        """Set initial online parameters.

        Parameters
        ----------
        qrs_amp_recent : int, float
            The mean of the signal QRS amplitudes.
        noise_amp_recent : int, float
            The mean of the signal noise amplitudes.
        rr_recent : int
            The mean of the signal R-R interval values.
        last_qrs_ind : int
            The index of the signal's early QRS detected.

        Returns
        -------
        N/A

        """
        self.qrs_amp_recent = qrs_amp_recent
        self.noise_amp_recent = noise_amp_recent
        # What happens if qrs_thr is calculated to be less than the explicit
        # min threshold? Should print warning?
        self.qrs_thr = max(
            0.25 * self.qrs_amp_recent + 0.75 * self.noise_amp_recent,
            self._mv_to_mwi(self.qrs_thr_min),
        )
        self.rr_recent = rr_recent
        self.last_qrs_ind = last_qrs_ind

        # No QRS detected initially
        self.last_qrs_peak_num = None

    def _set_default_init_params(self):
        """Set initial running parameters using default values.

        The steady state equation is:
          `qrs_thr = 0.25*qrs_amp + 0.75*noise_amp`

        Estimate that QRS amp is 10x noise amp, giving:
          `qrs_thr = 0.325 * qrs_amp or 13/40 * qrs_amp`

        Parameters
        ----------
        N/A

        Returns
        -------
        N/A

        """
        if self.verbose:
            print("Initializing using default parameters")
        qrs_thr_init = self._mv_to_mwi(self.qrs_thr_init)

        qrs_amp = 27 / 40 * qrs_thr_init
        noise_amp = qrs_amp / 10
        rr_recent = self.rr_init
        last_qrs_ind = 0

        self._set_init_params(
            qrs_amp_recent=qrs_amp,
            noise_amp_recent=noise_amp,
            rr_recent=rr_recent,
            last_qrs_ind=last_qrs_ind,
        )

        self.learned_init_params = False

    def _is_qrs(self, peak_num, backsearch=False):
        """Check whether a peak is a QRS complex.

        It is classified as QRS if it:

        - Comes after the refractory period.
        - Passes QRS threshold.
        - Is not a T-wave (check it if the peak is close to the previous QRS).

        Parameters
        ----------
        peak_num : int
            The peak number of the MWI signal to be inspected.
        backsearch: bool, optional
            Whether the peak is being inspected during backsearch.

        Returns
        -------
        bool
            Whether the peak is QRS (True) or not (False).

        """
        i = self.peak_inds_i[peak_num]
        if backsearch:
            qrs_thr = self.qrs_thr / 2
        else:
            qrs_thr = self.qrs_thr

        if i - self.last_qrs_ind > self.ref_period and self.sig_i[i] > qrs_thr:
            if i - self.last_qrs_ind < self.t_inspect_period:
                if self._is_twave(peak_num):
                    return False
            return True

        return False

    def _update_qrs(self, peak_num, backsearch=False):
        """Update live QRS parameters.

        Adjust the recent R-R intervals and QRS amplitudes, and the QRS threshold.

        Parameters
        ----------
        peak_num : int
            The peak number of the MWI signal where the QRS is detected.
        backsearch: bool, optional
            Whether the QRS was found via backsearch.

        Returns
        -------
        N/A

        """
        i = self.peak_inds_i[peak_num]

        # Update recent R-R interval if the beat is consecutive (do this
        # before updating self.last_qrs_ind)
        rr_new = i - self.last_qrs_ind
        if rr_new < self.rr_max:
            self.rr_recent = 0.875 * self.rr_recent + 0.125 * rr_new

        self.qrs_inds.append(i)
        self.last_qrs_ind = i
        # Peak number corresponding to last QRS
        self.last_qrs_peak_num = self.peak_num

        # QRS recent amplitude is adjusted twice as quickly if the peak
        # was found via backsearch
        if backsearch:
            self.backsearch_qrs_inds.append(i)
            self.qrs_amp_recent = 0.75 * self.qrs_amp_recent + 0.25 * self.sig_i[i]
        else:
            self.qrs_amp_recent = 0.875 * self.qrs_amp_recent + 0.125 * self.sig_i[i]

        self.qrs_thr = max(
            (0.25 * self.qrs_amp_recent + 0.75 * self.noise_amp_recent),
            self._mv_to_mwi(self.qrs_thr_min),
        )

        return

    def _is_twave(self, peak_num):
        """Check whether a segment is a T-wave.

        Classify a peak as a T-wave if its maximum absolute slope in the
        filtered signal is less than half that of the previous QRS.

        Parameters
        ----------
        peak_num : int
            The peak number of the MWI signal where the QRS is detected.

        Returns
        -------
        bool
            Whether a segment is a T-wave (True) or not (False).

        """
        i = self.peak_inds_i[peak_num]

        # Each slope needs at least two samples. The initial QRS may be
        # too close to the start of the signal or even before it.
        if self.qrs_radius < 2 or self.last_qrs_ind < self.qrs_radius:
            return False

        # Keep both windows on the same amplitude scale, regardless of polarity.
        sig_segment = self.sig_f[i - self.qrs_radius : i]
        last_qrs_segment = self.sig_f[
            self.last_qrs_ind - self.qrs_radius : self.last_qrs_ind
        ]

        segment_slope = np.max(np.abs(np.diff(sig_segment)))
        last_qrs_slope = np.max(np.abs(np.diff(last_qrs_segment)))
        return bool(segment_slope < 0.5 * last_qrs_slope)

    def _update_noise(self, peak_num):
        """Update live noise parameters.

        Parameters
        ----------
        peak_num : int
            The peak number.

        Returns
        -------
        N/A

        """
        i = self.peak_inds_i[peak_num]
        self.noise_amp_recent = 0.875 * self.noise_amp_recent + 0.125 * self.sig_i[i]
        return

    def _require_backsearch(self):
        """Determine whether a backsearch should be performed on prior peaks.

        Parameters
        ----------
        N/A

        Returns
        -------
        bool
            Whether to require backsearch (True) or not (False).

        """
        if self.peak_num == self.n_peaks_i - 1:
            # If we just return false, we may miss a chance to backsearch.
            # Update this?
            return False

        next_peak_ind = self.peak_inds_i[self.peak_num + 1]

        if next_peak_ind - self.last_qrs_ind > self.rr_recent * 1.66:
            return True
        else:
            return False

    def _backsearch(self):
        """Inspect peaks since the last detected QRS (if any) using a lower threshold.

        Parameters
        ----------
        N/A

        Returns
        -------
        N/A

        """
        if self.last_qrs_peak_num is not None:
            # Skip peaks a previous backsearch already rejected. A backsearch result
            # depends only on qrs_thr and last_qrs_ind, which change only in
            # _update_qrs, and _update_qrs moves last_qrs_peak_num to the current
            # peak. If either of these stops being true, remove this skip.
            start = max(self.last_qrs_peak_num, self._backsearch_peak_num) + 1
            for peak_num in range(start, self.peak_num + 1):
                if self._is_qrs(peak_num=peak_num, backsearch=True):
                    self._update_qrs(peak_num=peak_num, backsearch=True)
                # No need to update noise parameters if it was classified as
                # noise. It would have already been updated.
            self._backsearch_peak_num = self.peak_num

    def _run_detection(self):
        """Run the QRS detection after the signals and parameters have been set.

        Parameters
        ----------
        N/A

        Returns
        -------
        N/A

        """
        if self.verbose:
            print("Running QRS detection...")

        # Detected QRS indices
        self.qrs_inds = []
        # QRS indices found via backsearch
        self.backsearch_qrs_inds = []
        # Last peak number checked by a backsearch
        self._backsearch_peak_num = -1

        # Iterate through MWI signal peak indices
        for self.peak_num in range(self.n_peaks_i):
            if self._is_qrs(self.peak_num):
                self._update_qrs(self.peak_num)
            else:
                self._update_noise(self.peak_num)

            # Before continuing to the next peak, do backsearch if
            # necessary
            if self._require_backsearch():
                self._backsearch()

        # Detected indices are relative to starting sample
        if self.qrs_inds:
            self.qrs_inds = np.array(self.qrs_inds) + self.sampfrom
        else:
            self.qrs_inds = np.array(self.qrs_inds)

        if self.verbose:
            print("QRS detection complete.")

    @keyword_alias("sampfrom", "start")
    @keyword_alias("sampto", "stop")
    def detect(self, sampfrom=0, sampto=None, learn=True, verbose=True):
        """Detect QRS locations between two samples.

        Parameters
        ----------
        start : int, optional
            The first sample to run the detection on. ``sampfrom`` remains
            an alias.
        stop : int, optional
            The sample after the last one to run the detection on. By
            default, or if ``"end"``, the end of the signal. ``sampto``
            remains an alias.
        learn : bool, optional
            Whether to apply learning on the signal before running the
            main detection. If learning fails or is not conducted, the
            default configuration parameters will be used to initialize
            these variables. See the `XQRS._learn_init_params` docstring
            for details.
        verbose : bool, optional
            Whether to display the stages and outcomes of the detection
            process.

        Returns
        -------
        N/A

        Raises
        ------
        ValueError
            If ``start`` is negative, ``stop`` is past the end of the signal,
            or the selected range is too short to filter.

        """
        if sampfrom < 0:
            raise ValueError("'start' cannot be negative")
        self.sampfrom = sampfrom

        if sampto is None or (isinstance(sampto, str) and sampto == "end"):
            sampto = self.sig_len
        elif sampto > self.sig_len:
            raise ValueError("'stop' cannot exceed the signal length")
        self.sampto = sampto
        self.verbose = verbose

        # Don't attempt to run without any samples to detect beats in
        window = self.sig[sampfrom:sampto]
        if not window.size:
            self.qrs_inds = np.empty(0)
            if self.verbose:
                print("No samples in the selected range. Detection skipped.")
            return

        if np.isnan(window).all():
            self.qrs_inds = np.empty(0)
            if self.verbose:
                print("All samples are missing. Detection skipped.")
            return

        # Don't attempt to run on a flat signal
        if np.nanmax(window) == np.nanmin(window):
            self.qrs_inds = np.empty(0)
            if self.verbose:
                print("Flat signal. Detection skipped.")
            return

        # Get/set signal configuration fields from Conf object
        self._set_conf()
        # Bandpass filter the signal
        self._bandpass()
        # Compute moving wave integration of filtered signal
        self._mwi()

        # Initialize the running parameters
        if learn:
            self._learn_init_params()
        else:
            self._set_default_init_params()

        # Run the detection
        self._run_detection()


@keyword_alias("sig", "signal")
@keyword_alias("sampfrom", "start")
@keyword_alias("sampto", "stop")
def xqrs_detect(sig, fs, sampfrom=0, sampto=None, conf=None, learn=True, verbose=True):
    """Run the 'xqrs' QRS detection algorithm on a signal.

    See the docstring of the XQRS class for algorithm details.

    Parameters
    ----------
    signal : ndarray
        The input ECG signal to apply the QRS detection on. Missing samples
        (NaN) are skipped. ``sig`` remains an alias.
    fs : int, float
        The sampling frequency of the input signal.
    start : int, optional
        The first sample to run the detection on. ``sampfrom`` remains an
        alias.
    stop : int, optional
        The sample after the last one to run the detection on. By default,
        or if ``"end"``, the end of the signal. ``sampto`` remains an alias.
    conf : XQRS.Conf object, optional
        The configuration object specifying signal configuration
        parameters. See the docstring of the XQRS.Conf class.
    learn : bool, optional
        Whether to apply learning on the signal before running the main
        detection. If learning fails or is not conducted, the default
        configuration parameters will be used to initialize these
        variables.
    verbose : bool, optional
        Whether to display the stages and outcomes of the detection
        process.

    Returns
    -------
    qrs_indices : ndarray
        The indices of the detected QRS complexes.

    Raises
    ------
    ValueError
        If ``start`` is negative, ``stop`` is past the end of the signal, or
        the selected range is too short to filter.

    Examples
    --------
    >>> import wfdb
    >>> from wfdb import processing

    >>> record = wfdb.read_record("physionet://mitdb/1.0.0/100",
    ...                           layout="uniform", channels=[0], stop=10000)
    >>> qrs_indices = processing.xqrs_detect(
    ...     signal=record.signals.values[:, 0], fs=record.metadata.fs,
    ...     verbose=False,
    ... )

    """
    xqrs = XQRS(signal=sig, fs=fs, conf=conf)
    xqrs.detect(start=sampfrom, stop=sampto, learn=learn, verbose=verbose)
    return xqrs.qrs_indices


def time_to_sample_number(seconds, frequency):
    """Convert time to sample number.

    Parameters
    ----------
    seconds : int, float
        The input time in seconds.
    frequency : int, float
        The input frequency.

    Returns
    -------
    float
        The converted sample number.

    """
    return seconds * frequency + 0.5


class GQRS:
    """GQRS detection class.

    Attributes
    ----------
    N/A

    """

    class Conf:
        """Initial signal configuration object for this QRS detector.

        Attributes
        ----------
        fs : int, float
            The sampling frequency of the input signal.
        adc_gain : int, float
            The analogue to digital gain of the signal (the number of adus per
            physical unit).
        hr : int, float, optional
            Typical heart rate, in beats per minute.
        RRdelta : int, float, optional
            Typical difference between successive RR intervals in seconds.
        RRmin : int, float, optional
            Minimum RR interval ("refractory period"), in seconds.
        RRmax : int, float, optional
            Maximum RR interval, in seconds. Thresholds will be adjusted if no
            peaks are detected within this interval.
        QS : int, float, optional
            Typical QRS duration, in seconds.
        QT : int, float, optional
            Typical QT interval, in seconds.
        RTmin : int, float, optional
            Minimum interval between R and T peaks, in seconds.
        RTmax : int, float, optional
            Maximum interval between R and T peaks, in seconds.
        QRSa : int, float, optional
            Typical QRS peak-to-peak amplitude, in microvolts.
        QRSamin : int, float, optional
            Minimum QRS peak-to-peak amplitude, in microvolts.
        thresh : int, float, optional
            The relative amplitude detection threshold. Used to initialize the peak
            and QRS detection threshold.

        """

        def __init__(
            self,
            fs,
            adc_gain,
            hr=75,
            RRdelta=0.2,
            RRmin=0.28,
            RRmax=2.4,
            QS=0.07,
            QT=0.35,
            RTmin=0.25,
            RTmax=0.33,
            QRSa=750,
            QRSamin=130,
            thresh=1.0,
        ):
            self.fs = fs

            self.sps = int(time_to_sample_number(1, fs))
            self.spm = int(time_to_sample_number(60, fs))

            self.hr = hr
            self.RR = 60.0 / self.hr
            self.RRdelta = RRdelta
            self.RRmin = RRmin
            self.RRmax = RRmax
            self.QS = QS
            self.QT = QT
            self.RTmin = RTmin
            self.RTmax = RTmax
            self.QRSa = QRSa
            self.QRSamin = QRSamin
            self.thresh = thresh

            self._NORMAL = 1  # normal beat
            self._ARFCT = 16  # isolated QRS-like artifact
            self._NOTE = 22  # comment annotation
            self._TWAVE = 27  # T-wave peak
            self._NPEAKS = 64  # number of peaks buffered (per signal)
            self._BUFLN = 32768  # must be a power of 2, see qf()

            self.rrmean = int(self.RR * self.sps)
            self.rrdev = int(self.RRdelta * self.sps)
            self.rrmin = int(self.RRmin * self.sps)
            self.rrmax = int(self.RRmax * self.sps)

            self.rrinc = int(self.rrmean / 40)
            if self.rrinc < 1:
                self.rrinc = 1

            self.dt = int(self.QS * self.sps / 4)
            if self.dt < 1:
                raise Exception("Sampling rate is too low. Unable to use signal.")

            self.rtmin = int(self.RTmin * self.sps)
            self.rtmean = int(0.75 * self.QT * self.sps)
            self.rtmax = int(self.RTmax * self.sps)

            dv = adc_gain * self.QRSamin * 0.001
            self.pthr = int((self.thresh * dv * dv) / 6)
            self.qthr = self.pthr << 1
            self.pthmin = self.pthr >> 2
            self.qthmin = int((self.pthmin << 2) / 3)
            self.tamean = self.qthr  # initial value for mean T-wave amplitude

            # Filter constants and thresholds.
            self.dt2 = 2 * self.dt
            self.dt3 = 3 * self.dt
            self.dt4 = 4 * self.dt

            self.smdt = self.dt
            self.v1norm = self.smdt * self.dt * 64

            self.smt = 0
            self.smt0 = 0 + self.smdt

    class Peak:
        """Holds all of the peak information for the QRS object.

        Attributes
        ----------
        peak_time : int, float
            The time of the peak.
        peak_amp : int, float
            The amplitude of the peak.
        peak_type : str
            The type of the peak.

        """

        def __init__(self, peak_time, peak_amp, peak_type):
            self.time = peak_time
            self.amp = peak_amp
            self.type = peak_type
            self.next_peak = None
            self.prev_peak = None

    class Annotation:
        """Holds all of the annotation information for the QRS object.

        Attributes
        ----------
        ann_time : int, float
            The time of the annotation.
        ann_type : str
            The type of the annotation.
        ann_subtype : int
            The subtype of the annotation.
        ann_num : int
            The number of the annotation.

        """

        def __init__(self, ann_time, ann_type, ann_subtype, ann_num):
            self.time = ann_time
            self.type = ann_type
            self.subtype = ann_subtype
            self.num = ann_num

    def putann(self, annotation):
        """Add an annotation to the object.

        Parameters
        ----------
        annotation : Annotation object
            The annotation to be added.

        Returns
        -------
        N/A

        """
        self.annotations.append(copy.deepcopy(annotation))

    def detect(self, x, conf, adc_zero):
        """Run detection.

        Parameters
        ----------
        x : ndarray
            Array containing the digital signal.
        conf : XQRS.Conf object
            The configuration object specifying signal configuration
            parameters. See the docstring of the XQRS.Conf class.
        adc_zero : int
            The value produced by the ADC given a 0 Volt input.

        Returns
        -------
        QRS object
            The annotations that have been detected.

        """
        self.c = conf
        self.annotations = []
        self.sample_valid = False

        if len(x) < 1:
            return []

        self.x = x
        self.adc_zero = adc_zero

        self.qfv = np.zeros((self.c._BUFLN), dtype="int64")
        self.smv = np.zeros((self.c._BUFLN), dtype="int64")
        self.v1 = 0
        # Filter outputs computed ahead by _qf_ahead, if any
        self._ahead = None
        self._x_array = None

        t0 = 0
        self.tf = len(x) - 1
        self.t = 0 - self.c.dt4

        self.annot = GQRS.Annotation(0, "NOTE", 0, 0)

        # Cicular buffer of Peaks
        first_peak = GQRS.Peak(0, 0, 0)
        tmp = first_peak
        for _ in range(1, self.c._NPEAKS):
            tmp.next_peak = GQRS.Peak(0, 0, 0)
            tmp.next_peak.prev_peak = tmp
            tmp = tmp.next_peak
        tmp.next_peak = first_peak
        first_peak.prev_peak = tmp
        self.current_peak = first_peak

        if self.c.spm > self.c._BUFLN:
            if self.tf - t0 > self.c._BUFLN:
                tf_learn = t0 + self.c._BUFLN - self.c.dt4
            else:
                tf_learn = self.tf - self.c.dt4
        else:
            if self.tf - t0 > self.c.spm:
                tf_learn = t0 + self.c.spm - self.c.dt4
            else:
                tf_learn = self.tf - self.c.dt4

        self.countdown = -1
        self.state = "LEARNING"
        self.gqrs(t0, tf_learn)

        self.rewind_gqrs()

        self.state = "RUNNING"
        self.t = t0 - self.c.dt4
        self.gqrs(t0, self.tf)

        return self.annotations

    def rewind_gqrs(self):
        """Rewind the gqrs.

        Parameters
        ----------
        N/A

        Returns
        -------
        N/A

        """
        self.countdown = -1
        self.at(self.t)
        self.annot.time = 0
        self.annot.type = "NORMAL"
        self.annot.subtype = 0
        self.annot.num = 0
        p = self.current_peak
        for _ in range(self.c._NPEAKS):
            p.time = 0
            p.type = 0
            p.amp = 0
            p = p.next_peak

    def at(self, t):
        """Determine the value of the sample at the specified time.

        Parameters
        ----------
        t : int
            The time to search for the sample value.

        Returns
        -------
        N/A

        """
        if t < 0:
            self.sample_valid = True
            return self.x[0]
        if t > len(self.x) - 1:
            self.sample_valid = False
            return self.x[-1]
        self.sample_valid = True
        return self.x[t]

    def smv_at(self, t):
        """Determine the SMV value of the sample at the specified time.

        Parameters
        ----------
        t : int
            The time to search for the sample SMV value.

        Returns
        -------
        N/A

        """
        return self.smv[t & (self.c._BUFLN - 1)]

    def smv_put(self, t, v):
        """Put the SMV value of the sample at the specified time.

        Parameters
        ----------
        t : int
            The time to search for the sample value.
        v : int
            The value of the SMV.

        Returns
        -------
        N/A

        """
        self.smv[t & (self.c._BUFLN - 1)] = v

    def qfv_at(self, t):
        """Determine the QFV value of the sample at the specified time.

        Parameters
        ----------
        t : int
            The time to search for the sample QFV value.

        Returns
        -------
        N/A

        """
        return self.qfv[t & (self.c._BUFLN - 1)]

    def qfv_put(self, t, v):
        """Put the QFV value of the sample at the specified time.

        Parameters
        ----------
        t : int
            The time with which to start the analysis.
        v : int
            The value of the QFV.

        Returns
        -------
        N/A

        """
        self.qfv[t & (self.c._BUFLN - 1)] = v

    def sm(self, at_t):
        """Apply a trapezoidal low pass (smoothing) filter with a gain of 4*smdt.

        The filter is applied to the input signal sig before the QRS matched filter
        qf(). Before attempting to 'rewind' by more than BUFLN-smdt samples, reset smt
        and smt0.

        Parameters
        ----------
        at_t : int
            The time where the filter will be implemented.

        Returns
        -------
        smv_at : ndarray
            The smoothed signal.

        """
        # Calculate samp values from self.smt to at_t.
        smt = self.c.smt
        smdt = int(self.c.smdt)

        v = 0
        while at_t > smt:
            smt += 1
            # from dt+1 onwards
            if smt > int(self.c.smt0):
                tmp = int(
                    self.smv_at(smt - 1)
                    + self.at(smt + smdt)
                    + self.at(smt + smdt - 1)
                    - self.at(smt - smdt)
                    - self.at(smt - smdt - 1)
                )
                self.smv_put(smt, tmp)
                self.SIG_SMOOTH.append(tmp)
            # from 1 to dt. 0 is never calculated.
            else:
                v = int(self.at(smt))
                for j in range(1, smdt):
                    smtpj = self.at(smt + j)
                    smtlj = self.at(smt - j)
                    v += int(smtpj + smtlj)
                    self.smv_put(
                        smt,
                        (v << 1)
                        + self.at(smt + j + 1)
                        + self.at(smt - j - 1)
                        - self.adc_zero * (smdt << 2),
                    )

                    self.SIG_SMOOTH.append(
                        (v << 1)
                        + self.at(smt + j + 1)
                        + self.at(smt - j - 1)
                        - self.adc_zero * (smdt << 2)
                    )
        self.c.smt = smt

        return self.smv_at(at_t)

    def qf(self):
        """Evaluate the QRS detector filter for the next sample.

        Parameters
        ----------
        N/A

        Returns
        -------
        N/A

        """
        if self._qf_ahead():
            return

        # Do this first, to ensure that all of the other smoothed values
        # needed below are in the buffer
        dv2 = self.sm(self.t + self.c.dt4)
        dv2 -= self.smv_at(self.t - self.c.dt4)
        dv1 = int(self.smv_at(self.t + self.c.dt) - self.smv_at(self.t - self.c.dt))
        dv = dv1 << 1
        dv -= int(self.smv_at(self.t + self.c.dt2) - self.smv_at(self.t - self.c.dt2))
        dv = dv << 1
        dv += dv1
        dv -= int(self.smv_at(self.t + self.c.dt3) - self.smv_at(self.t - self.c.dt3))
        dv = dv << 1
        dv += dv2
        self.v1 += dv
        v0 = int(self.v1 / self.c.v1norm)
        self.qfv_put(self.t, v0 * v0)
        self.SIG_QRS.append(v0**2)

    def _qf_ahead(self):
        """Evaluate qf() from filter outputs computed ahead.

        After the first few samples, sm() and qf() are running sums that
        qf() advances by one sample per call, which is slow in Python. On
        the first call in that state, this computes their outputs for the
        next `_AHEAD_CHUNK_SIZE` calls with NumPy, giving the same integers,
        and then the next chunk when those have been used. Each call stores
        the next output in the buffer, as qf() would. The rest of the state
        that qf() updates is set at the end of each chunk, since only qf()
        and sm() read it.

        Returns
        -------
        bool
            Whether qf() was evaluated. If not, qf() is evaluated as usual.

        """
        ahead = self._ahead
        if ahead is None:
            ahead = self._compute_ahead()
            if ahead is None:
                # The running sums have not started yet
                return False
            self._ahead = ahead
        if not ahead:
            return False

        k = self.t - ahead["t0"]
        if k != ahead["used"]:
            # The calls did not follow on from each other, so go back to
            # qf() from here on, with the state it expects
            self._finish_ahead(ahead)
            self._ahead = False
            return False
        self.qfv[self.t & ahead["mask"]] = ahead["qfv_list"][k]
        ahead["used"] = k + 1
        if k == ahead["last"]:
            self._finish_ahead(ahead)
            # Compute the next chunk on the next call, unless this was the
            # last call
            self._ahead = False if ahead["final"] else None
        return True

    # The number of qf() outputs that _qf_ahead computes at a time
    _AHEAD_CHUNK_SIZE = 32768

    def _compute_ahead(self):
        """Compute the outputs of qf() for the next chunk of calls.

        Returns
        -------
        dict, bool or None
            The outputs and the information needed to use them, None if
            the running sums have not started yet, or False if the outputs
            cannot be computed this way (for example, for a signal that is
            not made of integers).

        """
        c = self.c
        t0 = self.t
        smt = c.smt
        if smt <= int(c.smt0):
            return None
        smdt = int(c.smdt)
        if self._x_array is None:
            self._x_array = np.asarray(self.x)
        x = self._x_array
        # A float signal is rounded at every step of sm(), so it cannot be
        # summed ahead. Unsigned 64-bit integers do not mix with int64.
        if not (x.dtype.kind == "i" or (x.dtype.kind == "u" and x.dtype.itemsize < 8)):
            return False
        tf = len(x) - 1
        # qf() is called once per sample until sm() reads past the end of
        # the signal, after the call at t_last
        t_last = tf - 3 * c.dt + 2
        if smt != t0 + c.dt4 - 1 or t_last < t0:
            return False
        t_stop = min(t_last, t0 + self._AHEAD_CHUNK_SIZE - 1)

        # Smoothed values, for samples t0 - dt4 to t_stop + dt4. Those up to
        # smt are already in the buffer. Later ones are the running sum in
        # sm(), with samples before the start or after the end taken from
        # the first or last sample, as in at().
        lo = t0 - c.dt4
        hi = t_stop + c.dt4
        mask = c._BUFLN - 1
        known = self.smv[np.arange(lo, smt + 1) & mask]
        s = np.arange(smt + 1, hi + 1)
        # The samples that sm() reads for this chunk
        x_lo = min(max(smt - smdt, 0), tf)
        x_hi = min(max(hi + smdt, 0), tf)
        x = x[x_lo : x_hi + 1].astype(np.int64)

        def at(t):
            return x[np.clip(t, 0, tf) - x_lo]

        step = at(s + smdt) + at(s + smdt - 1) - at(s - smdt) - at(s - smdt - 1)
        new = self.smv[smt & mask] + np.cumsum(step)
        smv = np.concatenate([known, new])

        t = np.arange(t0, t_stop + 1) - lo

        def diff(d):
            return smv[t + d] - smv[t - d]

        dv1 = diff(c.dt)
        dv = (((dv1 << 1) - diff(c.dt2)) << 1) + dv1 - diff(c.dt3)
        dv = (dv << 1) + diff(c.dt4)
        v1 = self.v1 + np.cumsum(dv)
        v0 = np.trunc(v1 / c.v1norm).astype(np.int64)
        # qf() stores v0 * v0 in an int64 buffer, which raises an
        # OverflowError if it is too large. Leave that to qf().
        if np.any(np.abs(v0) > 3037000499):
            return False
        qfv = (v0 * v0).tolist()

        return {
            "t0": t0,
            "last": len(qfv) - 1,
            "final": t_stop == t_last,
            "used": 0,
            "mask": mask,
            "lo": lo,
            "smv": smv,
            "new": new,
            "v1": v1,
            "qfv_list": qfv,
        }

    def _finish_ahead(self, ahead):
        """Set the state as qf() would after the outputs computed ahead.

        The state is set as after the last output that was used: the
        smoothed values go into the buffer, and the outputs into SIG_SMOOTH
        and SIG_QRS.

        """
        used = ahead["used"]
        c = self.c
        c.smt = ahead["t0"] + c.dt4 - 1 + used
        self.v1 = ahead["v1"][used - 1]
        # sm() last reads the sample at smt - smdt - 1, which is past the
        # end of the signal after the last output
        if ahead["final"] and used - 1 == ahead["last"]:
            self.sample_valid = False
        start = max(ahead["lo"], c.smt - c._BUFLN + 1)
        i = np.arange(start, c.smt + 1)
        self.smv[i & ahead["mask"]] = ahead["smv"][i - ahead["lo"]]
        self.SIG_SMOOTH.extend(ahead["new"][:used].tolist())
        self.SIG_QRS.extend(ahead["qfv_list"][:used])

    def gqrs(self, from_sample, to_sample):
        """The GQRS algorithm.

        Parameters
        ----------
        from_sample : int
            The sample to start at.
        to_sample : int
            The sample to end at.

        Returns
        -------
        N/A

        """
        q0 = None
        q1 = 0
        q2 = 0
        rr = None
        rrd = None
        rt = None
        rtd = None
        rtdmin = None

        p = None  # (Peak)
        q = None  # (Peak)
        r = None  # (Peak)
        tw = None  # (Peak)

        last_peak = from_sample
        last_qrs = from_sample

        self.SIG_SMOOTH = []
        self.SIG_QRS = []

        def add_peak(peak_time, peak_amp, peak_type):
            """Add a peak.

            Parameters
            ----------
            peak_time : int, float
                The time of the peak.
            peak_amp : int, float
                The amplitude of the peak.
            peak_type : int
                The type of peak.

            Returns
            -------
            N/A

            """
            p = self.current_peak.next_peak
            p.time = peak_time
            p.amp = peak_amp
            p.type = peak_type
            self.current_peak = p
            p.next_peak.amp = 0

        def peaktype(p):
            """The neighborhood consists of all other peaks within rrmin.

            Normally, "most prominent" is equivalent to "largest in amplitude", but this
            is not always true.  For example, consider three consecutive peaks a, b, c
            such that a and b share a neighborhood, b and c share a neighborhood, but a
            and c do not; and suppose that amp(a) > amp(b) > amp(c).  In this case, if
            there are no other peaks, a is the most prominent peak in the (a, b)
            neighborhood.  Since b is thus identified as a non-prominent peak, c becomes
            the most prominent peak in the (b, c) neighborhood. This is necessary to
            permit detection of low-amplitude beats that closely precede or follow beats
            with large secondary peaks (as, for example, in R-on-T PVCs).

            Parameters
            ----------
            p : Peak object
                The peak to be analyzed.

            Returns
            -------
            int
                Whether the input peak is the most prominent peak in its
                neighborhood (1) or not (2).

            """
            if p.type:
                return p.type
            else:
                a = p.amp
                t0 = p.time - self.c.rrmin
                t1 = p.time + self.c.rrmin

                if t0 < 0:
                    t0 = 0

                pp = p.prev_peak
                while t0 < pp.time and pp.time < pp.next_peak.time:
                    if pp.amp == 0:
                        break
                    if a < pp.amp and peaktype(pp) == 1:
                        p.type = 2
                        return p.type
                    # end:
                    pp = pp.prev_peak

                pp = p.next_peak
                while pp.time < t1 and pp.time > pp.prev_peak.time:
                    if pp.amp == 0:
                        break
                    if a < pp.amp and peaktype(pp) == 1:
                        p.type = 2
                        return p.type
                    # end:
                    pp = pp.next_peak

                p.type = 1
                return p.type

        def find_missing(r, p):
            """Find the missing peaks.

            Parameters
            ----------
            r : Peak object
                The real peak.
            p : Peak object
                The peak to be analyzed.

            Returns
            -------
            s : Peak object
                The missing peak.

            """
            if r is None or p is None:
                return None

            minrrerr = p.time - r.time

            s = None
            q = r.next_peak
            while q.time < p.time:
                if peaktype(q) == 1:
                    rrtmp = q.time - r.time
                    rrerr = rrtmp - self.c.rrmean
                    if rrerr < 0:
                        rrerr = -rrerr
                    if rrerr < minrrerr:
                        minrrerr = rrerr
                        s = q
                # end:
                q = q.next_peak

            return s

        r = None
        next_minute = 0
        minutes = 0
        qfv = self.qfv
        mask = self.c._BUFLN - 1
        while self.t <= to_sample + self.c.sps:
            if self.countdown < 0:
                if self.sample_valid:
                    self.qf()
                else:
                    self.countdown = int(time_to_sample_number(1, self.c.fs))
                    self.state = "CLEANUP"
            else:
                self.countdown -= 1
                if self.countdown < 0:
                    break

            # The same as qfv_at(), without the cost of a method call
            q0 = qfv[self.t & mask]
            q1 = qfv[(self.t - 1) & mask]
            q2 = qfv[(self.t - 2) & mask]
            # state == RUNNING only
            if q1 > self.c.pthr and q2 < q1 and q1 >= q0 and self.t > self.c.dt4:
                add_peak(self.t - 1, q1, 0)
                last_peak = self.t - 1
                p = self.current_peak.next_peak
                while p.time < self.t - self.c.rtmax:
                    if p.time >= self.annot.time + self.c.rrmin and peaktype(p) == 1:
                        if p.amp > self.c.qthr:
                            rr = p.time - self.annot.time
                            q = find_missing(r, p)
                            if (
                                rr > self.c.rrmean + 2 * self.c.rrdev
                                and rr > 2 * (self.c.rrmean - self.c.rrdev)
                                and q is not None
                            ):
                                p = q
                                rr = p.time - self.annot.time
                                self.annot.subtype = 1
                            rrd = rr - self.c.rrmean
                            if rrd < 0:
                                rrd = -rrd
                            self.c.rrdev += (rrd - self.c.rrdev) >> 3
                            if rrd > self.c.rrinc:
                                rrd = self.c.rrinc
                            if rr > self.c.rrmean:
                                self.c.rrmean += rrd
                            else:
                                self.c.rrmean -= rrd
                            if p.amp > self.c.qthr * 4:
                                self.c.qthr += 1
                            elif p.amp < self.c.qthr:
                                self.c.qthr -= 1
                            if self.c.qthr > self.c.pthr * 20:
                                self.c.qthr = self.c.pthr * 20
                            last_qrs = p.time

                            if self.state == "RUNNING":
                                self.annot.time = p.time - self.c.dt2
                                self.annot.type = "NORMAL"
                                qsize = int(p.amp * 10.0 / self.c.qthr)
                                if qsize > 127:
                                    qsize = 127
                                self.annot.num = qsize
                                self.putann(self.annot)
                                self.annot.time += self.c.dt2

                            # look for this beat's T-wave
                            tw = None
                            rtdmin = self.c.rtmean
                            q = p.next_peak
                            while q.time > self.annot.time:
                                rt = q.time - self.annot.time - self.c.dt2
                                if rt < self.c.rtmin:
                                    # end:
                                    q = q.next_peak
                                    continue
                                if rt > self.c.rtmax:
                                    break
                                rtd = rt - self.c.rtmean
                                if rtd < 0:
                                    rtd = -rtd
                                if rtd < rtdmin:
                                    rtdmin = rtd
                                    tw = q
                                # end:
                                q = q.next_peak
                            if tw is not None:
                                tmp_time = tw.time - self.c.dt2
                                tann = GQRS.Annotation(
                                    tmp_time,
                                    "TWAVE",
                                    (
                                        1
                                        if tmp_time > self.annot.time + self.c.rtmean
                                        else 0
                                    ),
                                    rtdmin,
                                )
                                # if self.state == "RUNNING":
                                #     self.putann(tann)
                                rt = tann.time - self.annot.time
                                self.c.rtmean += (rt - self.c.rtmean) >> 4
                                if self.c.rtmean > self.c.rtmax:
                                    self.c.rtmean = self.c.rtmax
                                elif self.c.rtmean < self.c.rtmin:
                                    self.c.rtmean = self.c.rrmin
                                tw.type = 2  # mark T-wave as secondary
                            r = p
                            q = None
                            self.annot.subtype = 0
                        elif (
                            self.t - last_qrs > self.c.rrmax
                            and self.c.qthr > self.c.qthmin
                        ):
                            self.c.qthr -= self.c.qthr >> 4
                    # end:
                    p = p.next_peak
            elif self.t - last_peak > self.c.rrmax and self.c.pthr > self.c.pthmin:
                self.c.pthr -= self.c.pthr >> 4

            self.t += 1
            if self.t >= next_minute:
                next_minute += self.c.spm
                minutes += 1
                if minutes >= 60:
                    minutes = 0

        if self.state == "LEARNING":
            return

        # Mark the last beat or two.
        p = self.current_peak.next_peak
        while p.time < p.next_peak.time:
            if (
                p.time >= self.annot.time + self.c.rrmin
                and p.time < self.tf
                and peaktype(p) == 1
            ):
                self.annot.type = "NORMAL"
                self.annot.time = p.time
                self.putann(self.annot)
            # end:
            p = p.next_peak


@keyword_alias("sig", "signal")
@keyword_alias("d_sig", "digital_signal")
def gqrs_detect(
    sig=None,
    fs=None,
    d_sig=None,
    adc_gain=None,
    adc_zero=None,
    threshold=1.0,
    hr=75,
    RRdelta=0.2,
    RRmin=0.28,
    RRmax=2.4,
    QS=0.07,
    QT=0.35,
    RTmin=0.25,
    RTmax=0.33,
    QRSa=750,
    QRSamin=130,
):
    """Detect QRS locations in a single channel ecg.

    Functionally, a direct port of the GQRS algorithm from the original WFDB package.
    Accepts either a physical signal, or a digital signal with known adc_gain and
    adc_zero. See the notes below for a summary of the program. This algorithm is not
    being developed/supported.

    Parameters
    ----------
    signal : 1d numpy array, optional
        The input physical signal. The detection algorithm which replicates
        the original, works using digital samples, and this physical option is
        provided as a convenient interface. If this is the specified input
        signal, automatic adc is performed using 24 bit precision, to obtain
        the `d_sig`, `adc_gain`, and `adc_zero` parameters. There may be minor
        differences in detection results (ie. an occasional 1 sample
        difference) between using `signal` and `d_sig`. To replicate the exact
        output of the original GQRS algorithm, use the `digital_signal` argument
        instead, with the parameters described in the notes below. Missing
        samples (NaN) are replaced with the last valid sample before them, as
        in the original, or with the first valid sample at the start of the
        signal. ``sig`` remains an alias for ``signal``.
    fs : int, float, optional
        The sampling frequency of the signal.
    digital_signal : 1d numpy array, optional
        The input digital signal. If this is the specified input signal rather
        than `signal`, the `adc_gain` and `adc_zero` parameters must be specified.
        Masked samples, which ``read_record(..., kind="digital")`` gives for
        missing samples, are replaced in the same way as NaN in `signal`. Other
        values that mark a missing sample are not recognised, because they
        depend on the signal format. ``d_sig`` remains an alias.
    adc_gain : int, float, optional
        The analogue to digital gain of the signal (the number of adus per
        physical unit).
    adc_zero : int, optional
        The value produced by the ADC given a 0 Volt input.
    threshold : int, float, optional
        The relative amplitude detection threshold. Used to initialize the peak
        and QRS detection threshold.
    hr : int, float, optional
        Typical heart rate, in beats per minute.
    RRdelta : int, float, optional
        Typical difference between successive RR intervals in seconds.
    RRmin : int, float, optional
        Minimum RR interval ("refractory period"), in seconds.
    RRmax : int, float, optional
        Maximum RR interval, in seconds. Thresholds will be adjusted if no
        peaks are detected within this interval.
    QS : int, float, optional
        Typical QRS duration, in seconds.
    QT : int, float, optional
        Typical QT interval, in seconds.
    RTmin : int, float, optional
        Minimum interval between R and T peaks, in seconds.
    RTmax : int, float, optional
        Maximum interval between R and T peaks, in seconds.
    QRSa : int, float, optional
        Typical QRS peak-to-peak amplitude, in microvolts.
    QRSamin : int, float, optional
        Minimum QRS peak-to-peak amplitude, in microvolts.

    Returns
    -------
    qrs_locs : ndarray
        Detected QRS locations.

    Notes
    -----
    This function should not be used for signals with fs <= 50Hz.

    The default parameters are those of the ``gqrs.conf`` file distributed
    with WFDB, so the results match ``gqrs -c gqrs.conf``. Without a
    configuration file, WFDB's ``gqrs`` uses ``RRmin=0.2``, ``RTmin=0.21``,
    ``RTmax=0.35`` and ``QRSamin=150`` instead, and can find different beats.
    To match ``gqrs`` run without ``-c``, pass these four values.

    The algorithm theoretically works as follows:

    - Load in configuration parameters. They are used to set/initialize the:

      * allowed R-R interval limits (fixed)
      * initial recent R-R interval (running)
      * QRS width, used for detection filter widths (fixed)
      * allowed R-T interval limits (fixed)
      * initial recent R-T interval (running)
      * initial peak amplitude detection threshold (running)
      * initial QRS amplitude detection threshold (running)
      * `Note`: this algorithm does not normalize signal amplitudes, and
        hence is highly dependent on configuration amplitude parameters.

    - Apply trapezoid low-pass filtering to the signal.
    - Convolve a QRS matched filter with the filtered signal.
    - Run the learning phase using a calculated signal length: detect QRS and
      non-qrs peaks as in the main detection phase, without saving the QRS
      locations. During this phase, running parameters of recent intervals
      and peak/qrs thresholds are adjusted.
    - Run the detection::

        if a sample is bigger than its immediate neighbors and larger
        than the peak detection threshold, it is a peak.
            if it is further than RRmin from the previous QRS, and is a
            primary peak.
                if it is further than 2 standard deviations from the
                previous QRS, do a backsearch for a missed low amplitude
                beat.
                    return the primary peak between the current sample
                    and the previous QRS if any.
                if it surpasses the QRS threshold, it is a QRS complex
                    save the QRS location.
                    update running R-R interval and QRS amplitude parameters.
                    look for the QRS complex's T-wave and mark it if
                    found.
        else if it is not a peak.
            lower the peak detection threshold if the last peak found
            was more than RRmax ago, and not already at its minimum.

    A peak is secondary if there is a larger peak within its neighborhood
    (time +- rrmin), or if it has been identified as a T-wave associated with a
    previous primary peak. A peak is primary if it is largest in its neighborhood,
    or if the only larger peaks are secondary.

    The above describes how the algorithm should theoretically work, but there
    are bugs which make the program contradict certain parts of its supposed
    logic. A list of issues from the original c, code and hence this python
    implementation can be found here:

    https://github.com/bemoody/wfdb/issues/17

    Examples
    --------
    >>> import numpy as np
    >>> import wfdb
    >>> from wfdb import processing

    >>> # Detect using a physical input signal
    >>> record = wfdb.read_record("physionet://mitdb/1.0.0/100",
    ...                           layout="uniform", channels=[0], stop=10000)
    >>> qrs_locs = processing.gqrs_detect(
    ...     signal=record.signals.values[:, 0], fs=record.metadata.fs
    ... )

    >>> # Detect using a digital input signal
    >>> digital = wfdb.read_record("physionet://mitdb/1.0.0/100",
    ...                            layout="uniform", channels=[0], stop=10000,
    ...                            kind="digital")
    >>> channel = digital.metadata.channels[0]
    >>> qrs_locs_2 = processing.gqrs_detect(
    ...     digital_signal=digital.signals.values[:, 0],
    ...     fs=digital.metadata.fs,
    ...     adc_gain=channel.logical.adc_gain,
    ...     adc_zero=channel.storage.adc_zero,
    ... )

    """
    # Perform adc if input signal is physical
    if sig is not None:
        record = Record(p_signal=sig.reshape([-1, 1]), fmt=["24"])
        record.set_d_features(do_adc=True)
        d_sig = record.d_signal[:, 0]
        adc_zero = 0
        adc_gain = record.adc_gain[0]
        missing = np.isnan(sig).ravel()
    else:
        missing = np.ma.getmaskarray(d_sig).ravel()
        d_sig = np.ma.getdata(d_sig)

    # Hold the last valid sample in a gap, like WFDB's gqrs. A gap at the
    # start gets the first valid sample, and a signal without any valid
    # samples is flat.
    if missing.all():
        d_sig = np.zeros(len(d_sig), dtype=np.int64)
    elif missing.any():
        source = np.arange(len(d_sig))
        source[missing] = np.argmin(missing)
        d_sig = d_sig[np.maximum.accumulate(source)]

    conf = GQRS.Conf(
        fs=fs,
        adc_gain=adc_gain,
        hr=hr,
        RRdelta=RRdelta,
        RRmin=RRmin,
        RRmax=RRmax,
        QS=QS,
        QT=QT,
        RTmin=RTmin,
        RTmax=RTmax,
        QRSa=QRSa,
        QRSamin=QRSamin,
        thresh=threshold,
    )
    gqrs = GQRS()

    annotations = gqrs.detect(x=d_sig, conf=conf, adc_zero=adc_zero)

    return np.array([a.time for a in annotations])


# This function includes code from SciPy, which is licensed under the
# BSD 3-Clause "New" or "Revised" License.
# The original code can be found at:
# https://github.com/scipy/scipy/blob/v1.14.0/scipy/signal/_wavelets.py#L316-L359

# Copyright (c) 2001-2002 Enthought, Inc. 2003, SciPy Developers.
# All rights reserved.

# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions
# are met:

# 1. Redistributions of source code must retain the above copyright
#    notice, this list of conditions and the following disclaimer.

# 2. Redistributions in binary form must reproduce the above
#    copyright notice, this list of conditions and the following
#    disclaimer in the documentation and/or other materials provided
#    with the distribution.

# 3. Neither the name of the copyright holder nor the names of its
#    contributors may be used to endorse or promote products derived
#    from this software without specific prior written permission.

# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
# "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
# LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
# A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
# OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
# SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
# LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
# DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
# THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
# (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
# OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.


def ricker(points, a):
    """Return a Ricker wavelet, also known as the "Mexican hat wavelet".

    It models the function:

        ``A * (1 - (x/a)**2) * exp(-0.5*(x/a)**2)``,

    where ``A = 2/(sqrt(3*a)*(pi**0.25))``.

    This function is copied from the `scipy` library which
    removed it from version 1.15.0.

    Parameters
    ----------
    points : int
        Number of points in `vector`.
        Will be centered around 0.
    a : scalar
        Width parameter of the wavelet.

    Returns
    -------
    vector : (N,) ndarray
        Array of length `points` in shape of ricker curve.

    Examples
    --------
    >>> import matplotlib.pyplot as plt
    >>> from wfdb.processing.qrs import ricker

    >>> points = 100
    >>> a = 4.0
    >>> vec2 = ricker(points, a)
    >>> print(len(vec2))
    100
    >>> _ = plt.plot(vec2)
    >>> plt.show()

    """
    A = 2 / (np.sqrt(3 * a) * (np.pi**0.25))
    wsq = a**2
    vec = np.arange(0, points) - (points - 1.0) / 2
    xsq = vec**2
    mod = 1 - xsq / wsq
    gauss = np.exp(-xsq / (2 * wsq))
    total = A * mod * gauss
    return total
