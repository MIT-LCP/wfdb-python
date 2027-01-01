import io
import math
import os
import sys

import numpy as np

from wfdb.io import _coreio, download, util
from wfdb.io._coreio import READ_URI_PROTOCOLS
from wfdb.io._deprecation import deprecated_internal_method

MAX_I32 = 2147483647
MIN_I32 = -2147483648

CHECKSUM_MODULUS = 65536
_FORMAT8_PREFIX_CHUNK_BYTES = 8 * 1024 * 1024
_SELECTED_CHUNK_BYTES = 256 * 1024
# The smallest and largest blocks in which to read a remote FLAC file, in bytes
MIN_FLAC_BLOCK_SIZE = 64 * 1024
MAX_FLAC_BLOCK_SIZE = 5 * 1024 * 1024
# A shorter response than this to a request for more is not part of the file
MIN_FLAC_RESPONSE_SIZE = 16 * 1024
# The other protocols already read FLAC files in small parts or keep them whole
FLAC_BLOCK_PROTOCOLS = ("https://", "http://", "s3://", "gs://", "az://")

# Formats in which all samples align with integer (power-of-two) boundaries
ALIGNED_FMTS = ["8", "16", "32", "61", "80", "160"]
# Formats in which not all samples align with integer boundaries
UNALIGNED_FMTS = ["212", "310", "311", "24"]
# Formats in which samples are encoded in a variable number of bits
COMPRESSED_FMTS = ["508", "516", "524"]
# Formats which are stored in offset binary form
OFFSET_FMTS = ["80", "160"]
# All WFDB dat formats, as given by the WFDB specification:
# https://github.com/wfdb/wfdb-spec/blob/v2.0.0/spec/encodings/signal-files.md
DAT_FMTS = ALIGNED_FMTS + UNALIGNED_FMTS + COMPRESSED_FMTS
# Formats that wr_dat_file can encode.
WRITABLE_FMTS = ("80", "212", "16", "24", "32", "508", "516", "524")

# Bytes required to hold each sample (including wasted space) for each
# WFDB dat formats
BYTES_PER_SAMPLE = {
    "8": 1,
    "16": 2,
    "24": 3,
    "32": 4,
    "61": 2,
    "80": 1,
    "160": 2,
    "212": 1.5,
    "310": 4 / 3.0,
    "311": 4 / 3.0,
    "508": 0,
    "516": 0,
    "524": 0,
}

# The bit resolution of each WFDB dat format
BIT_RES = {
    # Null signal (no samples). 12 bits is the WFDB library's default resolution
    # (WFDB_DEFRES) for formats without a natural one.
    "0": 12,
    "8": 8,
    "16": 16,
    "24": 24,
    "32": 32,
    "61": 16,
    "80": 8,
    "160": 16,
    "212": 12,
    "310": 10,
    "311": 10,
    "508": 8,
    "516": 16,
    "524": 24,
}


# Numpy dtypes used to load dat files of each format.
DATA_LOAD_TYPES = {
    "8": "<i1",
    "16": "<i2",
    "24": "<u1",
    "32": "<i4",
    "61": ">i2",
    "80": "<u1",
    "160": "<u2",
    "212": "<u1",
    "310": "<u1",
    "311": "<u1",
}

# Minimum and maximum digital sample values for each of the WFDB dat
# formats.
SAMPLE_VALUE_RANGE = {
    "80": (-(2**7), 2**7 - 1),
    "508": (-(2**7), 2**7 - 1),
    "310": (-(2**9), 2**9 - 1),
    "311": (-(2**9), 2**9 - 1),
    "212": (-(2**11), 2**11 - 1),
    "16": (-(2**15), 2**15 - 1),
    "61": (-(2**15), 2**15 - 1),
    "160": (-(2**15), 2**15 - 1),
    "516": (-(2**15), 2**15 - 1),
    "24": (-(2**23), 2**23 - 1),
    "524": (-(2**23), 2**23 - 1),
    "32": (-(2**31), 2**31 - 1),
    "8": (-(2**31), 2**31 - 1),
}

# Digital value used to represent a missing/invalid sample, in each of the
# WFDB dat formats.
INVALID_SAMPLE_VALUE = {
    "0": None,
    "80": -(2**7),
    "508": -(2**7),
    "310": -(2**9),
    "311": -(2**9),
    "212": -(2**11),
    "16": -(2**15),
    "61": -(2**15),
    "160": -(2**15),
    "516": -(2**15),
    "24": -(2**23),
    "524": -(2**23),
    "32": -(2**31),
    "8": None,
}


def _checksum(values):
    """Return the WFDB checksum of one channel of digital samples.

    Parameters
    ----------
    values : array_like
        The digital samples of a single channel.

    Returns
    -------
    int
        The sum of the samples modulo 65536, as a signed 16-bit integer.

    """
    return _signed_checksum(int(np.sum(values)))


def _signed_checksum(total):
    """Return a sum modulo 65536 as a signed 16-bit integer."""
    half = CHECKSUM_MODULUS // 2
    return (total + half) % CHECKSUM_MODULUS - half


def _checksums(signal):
    """Return the WFDB checksum of each channel (column) of a 2-D signal array.

    Parameters
    ----------
    signal : ndarray
        A 2-D array of digital samples with one column per channel.

    Returns
    -------
    list of int
        The sum of each column modulo 65536, as a signed 16-bit integer.

    """
    return [_signed_checksum(int(c)) for c in np.sum(signal, axis=0)]


def _digital_initial_values(values, *, expanded=False):
    """Return the first digital sample of each channel from explicit arrays."""
    if expanded:
        return [channel[0] for channel in values]
    return list(values[0, :])


def _digital_checksums(values, *, expanded=False):
    """Return per-channel checksums from explicit digital arrays."""
    if expanded:
        return [_checksum(channel) for channel in values]
    return _checksums(values)


def _digital_feature_values(values, samps_per_frame=None, *, expanded=False):
    """Derive frame and channel counts, initial values, and checksums."""
    if expanded:
        sig_len = int(len(values[0]) / samps_per_frame[0])
        n_sig = len(values)
    else:
        sig_len, n_sig = values.shape
    return (
        sig_len,
        n_sig,
        _digital_initial_values(values, expanded=expanded),
        _digital_checksums(values, expanded=expanded),
    )


def _adc_inplace(p_signal, adc_gain, baseline, d_nan):
    """Convert one physical array using the existing WFDB rounding rule."""
    nanlocs = np.isnan(p_signal)
    markerless = (
        d_nan is None if p_signal.ndim == 1 else any(marker is None for marker in d_nan)
    )
    if markerless:
        if p_signal.ndim == 1 and np.any(nanlocs):
            raise ValueError("format without a missing-sample marker cannot encode NaN")
        if p_signal.ndim == 2:
            for channel, marker in enumerate(d_nan):
                if marker is None and np.any(nanlocs[:, channel]):
                    raise ValueError(
                        "format without a missing-sample marker cannot encode NaN"
                    )
    p_signal = p_signal.astype("float64", copy=False)
    np.multiply(p_signal, adc_gain, p_signal)
    np.add(p_signal, baseline, p_signal)
    np.round(p_signal, 0, p_signal)
    if not markerless:
        np.copyto(p_signal, d_nan, where=nanlocs)
    elif p_signal.ndim == 2:
        for channel, marker in enumerate(d_nan):
            if marker is not None and np.any(nanlocs[:, channel]):
                p_signal[nanlocs[:, channel], channel] = marker
    return p_signal.astype("int64", copy=False)


def _adc_values(values, formats, adc_gain, baseline, *, expanded=False, inplace=False):
    """Convert explicit physical arrays to digital arrays."""
    d_nans = _digi_nan(formats)
    if expanded:
        if inplace:
            for ch, channel in enumerate(values):
                values[ch] = _adc_inplace(
                    channel, adc_gain[ch], baseline[ch], d_nans[ch]
                )
            return values
        return [
            _adc_inplace(
                channel.astype("float64"), adc_gain[ch], baseline[ch], d_nans[ch]
            )
            for ch, channel in enumerate(values)
        ]
    if not inplace:
        values = values.astype("float64")
    return _adc_inplace(values, adc_gain, baseline, d_nans)


def _resolved_write_checksums(values, previous, *, expanded=False):
    """Keep omitted checksums omitted when writing samples."""
    checksums = _digital_checksums(values, expanded=expanded)
    for channel, declared in enumerate(previous):
        if declared is None:
            checksums[channel] = None
    return checksums


class SignalMixin:
    """Mixin class with signal methods. Inherited by Record class.

    Attributes
    ----------
    N/A


    """

    def _wr_dats(self, expanded, write_dir, wfdb_archive=None, *, signal_snapshot=None):
        """Write all dat files of a record.

        Use expanded=True to use e_d_signal instead of d_signal.

        Parameters
        ----------
        expanded : bool
            Whether to transform the `e_d_signal` attribute (True) or
            the `d_signal` attribute (False).
        write_dir : str
            The directory to write the output file to.
        wfdb_archive : WFDBArchive, optional
            An open .wfdb archive to write the dat files to, instead of
            `write_dir`.

        Returns
        -------
        N/A

        """
        if not self.n_sig:
            return

        if signal_snapshot is None:
            self._get_write_fields()

        if expanded:
            # Using list of arrays e_d_signal
            self.check_field("e_d_signal")
        else:
            # Check the validity of the d_signal field
            self.check_field("d_signal")

        # Check the cohesion of the d_signal field against the other
        # fields used to write the header.  (Note that for historical
        # reasons, this doesn't actually check any of the optional
        # header fields.)
        self._check_sig_cohesion([], expanded, signal_snapshot=signal_snapshot)

        # Write each of the specified dat files
        self._wr_dat_files(
            expanded=expanded,
            write_dir=write_dir,
            wfdb_archive=wfdb_archive,
            signal_snapshot=signal_snapshot,
        )

    def _check_sig_cohesion(self, write_fields, expanded, *, signal_snapshot=None):
        """Check the cohesion of d_signal/e_d_signal with the other fields.

        Parameters
        ----------
        write_fields : list
            All the fields used to write the header.
        expanded : bool
            Whether to transform the `e_d_signal` attribute (True) or
            the `d_signal` attribute (False).
        signal_snapshot : _SignalFieldSnapshot, optional
            Channel fields already used to write the header.

        Returns
        -------
        N/A

        """
        values = self.e_d_signal if expanded else self.d_signal
        _check_dat_values(
            signal_snapshot,
            values,
            expanded,
            self.sig_len,
            n_sig=self.n_sig,
            formats=self.fmt,
            samps_per_frame=self.samps_per_frame,
        )
        if self.n_sig <= 0:
            return

        # Direct callers may request checks of declared values. wr_dats passes
        # an empty write_fields list and therefore skips these checks.
        signal_field = "e_d_signal" if expanded else "d_signal"
        if "checksum" in write_fields:
            realchecksum = _digital_checksums(values, expanded=expanded)
            if self.checksum != realchecksum:
                print(f"The actual checksum of {signal_field} is: ", realchecksum)
                raise ValueError(
                    f"checksum field does not match actual checksum of {signal_field}"
                )
        if "init_value" in write_fields:
            realinit_value = _digital_initial_values(values, expanded=expanded)
            if self.init_value != realinit_value:
                print(f"The actual init_value of {signal_field} is: ", realinit_value)
                raise ValueError(
                    f"init_value field does not match actual init_value of {signal_field}"
                )

    def set_p_features(self, do_dac=False, expanded=False):
        """Set n_sig and sig_len using properties of the physical signal.

        Parameters
        ----------
        do_dac : bool, optional
            Whether to use the digital signal field to perform dac
            conversion to get the physical signal field beforehand.
        expanded : bool, optional
            Whether to transform the ``e_p_signal`` attribute (True) or
            the ``p_signal`` attribute (False). If True, ``samps_per_frame``
            attribute is also required.

        Returns
        -------
        N/A

        Notes
        -----
        To convert digital values first, ``fmt``, ``adc_gain``, and
        ``baseline`` must be set. These fields cannot be inferred from
        digital values.

        """
        if expanded:
            if do_dac:
                self.check_field("e_d_signal")
                self.check_field("fmt", "all")
                self.check_field("adc_gain", "all")
                self.check_field("baseline", "all")
                self.check_field("samps_per_frame", "all")

                # All required fields are present and valid. Perform DAC
                self.e_p_signal = self.dac(expanded)

            # Use e_p_signal to set fields
            self.check_field("e_p_signal", "all")
            self.sig_len = int(len(self.e_p_signal[0]) / self.samps_per_frame[0])
            self.n_sig = len(self.e_p_signal)
        else:
            if do_dac:
                self.check_field("d_signal")
                self.check_field("fmt", "all")
                self.check_field("adc_gain", "all")
                self.check_field("baseline", "all")

                # All required fields are present and valid. Perform DAC
                self.p_signal = self.dac()

            # Use p_signal to set fields
            self.check_field("p_signal")
            self.sig_len = self.p_signal.shape[0]
            self.n_sig = self.p_signal.shape[1]

    def set_d_features(self, do_adc=False, single_fmt=True, expanded=False):
        """Set several features using properties of the digital signal field.

        The features are n_sig, sig_len, init_value, checksum, and possibly (fmt,
        adc_gain, baseline).

        Parameters
        ----------
        do_adc : bool, optional
            Whether to use the physical signal field to perform adc
            conversion to get the digital signal field beforehand.
        single_fmt : bool, optional
            Whether to use a single digital format during adc, if it is
            performed.
        expanded : bool, optional
            Whether to transform the ``e_p_signal`` attribute (True) or
            the ``p_signal`` attribute (False).

        Returns
        -------
        N/A

        Notes
        -----
        With ``do_adc=True``, an unset ``fmt`` is inferred from the physical
        signal, provided neither ``adc_gain`` nor ``baseline`` is set. When
        ``fmt`` is set, both calibration fields must be set or both unset. If
        both are unset, they are calculated from the physical values. ADC then
        uses ``fmt``, ``adc_gain``, and ``baseline`` to create digital values.

        """
        if expanded:
            # adc is performed.
            if do_adc:
                self.check_field("e_p_signal", "all")

                # If there is no fmt set it, adc_gain, and baseline
                if self.fmt is None:
                    # Make sure that neither adc_gain nor baseline are set
                    if self.adc_gain is not None or self.baseline is not None:
                        raise Exception(
                            "If fmt is not set, gain and baseline may not be set either."
                        )
                    # Choose appropriate fmts based on estimated signal resolutions.
                    res = est_res(self.e_p_signal)
                    self.fmt = _wfdb_fmt(res, single_fmt)
                    self.adc_gain, self.baseline = self.calc_adc_params()
                # If there is a fmt set
                else:
                    self.check_field("fmt", "all")
                    # Neither field set
                    if self.adc_gain is None and self.baseline is None:
                        # Calculate and set optimal gain and baseline values to convert
                        # physical signals
                        self.adc_gain, self.baseline = self.calc_adc_params()
                    # Exactly one field set
                    elif (self.adc_gain is None) ^ (self.baseline is None):
                        raise Exception(
                            "If fmt is set, gain and baseline should both be set or not set."
                        )

                self.check_field("adc_gain", "all")
                self.check_field("baseline", "all")

                # All required fields are present and valid. Perform ADC
                self.e_d_signal = self.adc(expanded)

            # Use e_d_signal to set fields
            self.check_field("e_d_signal", "all")
            self.sig_len, self.n_sig, self.init_value, self.checksum = (
                _digital_feature_values(
                    self.e_d_signal, self.samps_per_frame, expanded=True
                )
            )
        else:
            # adc is performed.
            if do_adc:
                self.check_field("p_signal")

                # If there is no fmt set
                if self.fmt is None:
                    # Make sure that neither adc_gain nor baseline are set
                    if self.adc_gain is not None or self.baseline is not None:
                        raise Exception(
                            "If fmt is not set, gain and baseline may not be set either."
                        )
                    # Choose appropriate fmts based on estimated signal resolutions.
                    res = est_res(self.p_signal)
                    self.fmt = _wfdb_fmt(res, single_fmt)
                    # Calculate and set optimal gain and baseline values to convert
                    # physical signals
                    self.adc_gain, self.baseline = self.calc_adc_params()

                # If there is a fmt set
                else:
                    self.check_field("fmt", "all")
                    # Neither field set
                    if self.adc_gain is None and self.baseline is None:
                        # Calculate and set optimal gain and baseline values to convert
                        # physical signals
                        self.adc_gain, self.baseline = self.calc_adc_params()
                    # Exactly one field set
                    elif (self.adc_gain is None) ^ (self.baseline is None):
                        raise Exception(
                            "If fmt is set, gain and baseline should both be set or not set."
                        )

                self.check_field("adc_gain", "all")
                self.check_field("baseline", "all")

                # All required fields are present and valid. Perform ADC
                self.d_signal = self.adc()

            # Use d_signal to set fields
            self.check_field("d_signal")
            self.sig_len, self.n_sig, self.init_value, self.checksum = (
                _digital_feature_values(self.d_signal)
            )

    def adc(self, expanded=False, inplace=False):
        """Perform analogue to digital conversion of the physical signal.

        The signal is stored in p_signal if expanded is False, or in e_p_signal if
        expanded is True.

        The p_signal/e_p_signal, fmt, gain, and baseline fields must all be
        valid.

        If inplace is True, the adc will be performed inplace on the variable,
        the d_signal/e_d_signal attribute will be set, and the
        p_signal/e_p_signal field will be set to None.

        Parameters
        ----------
        expanded : bool, optional
            Whether to transform the `e_p_signal` attribute (True) or
            the `p_signal` attribute (False).
        inplace : bool, optional
            Whether to automatically set the object's corresponding
            digital signal attribute and set the physical
            signal attribute to None (True), or to return the converted
            signal as a separate variable without changing the original
            physical signal attribute (False).

        Returns
        -------
        d_signal : ndarray, optional
            The digital conversion of the signal. Either a 2d numpy
            array or a list of 1d numpy arrays.

        Examples
        --------
        >>> import wfdb
        >>> record = wfdb.rdrecord('100', pn_dir='mitdb', sampto=1000)
        >>> d_signal = record.adc()
        >>> record.adc(inplace=True)
        >>> record.dac(inplace=True)

        """
        values = self.e_p_signal if expanded else self.p_signal
        digital = _adc_values(
            values,
            self.fmt,
            self.adc_gain,
            self.baseline,
            expanded=expanded,
            inplace=inplace,
        )
        if inplace:
            if expanded:
                self.e_d_signal = digital
                self.e_p_signal = None
            else:
                self.d_signal = digital
                self.p_signal = None
            return None
        return digital

    def dac(self, expanded=False, return_res=64, inplace=False):
        """Perform the digital to analogue conversion of the signal.

        The signal is stored in `d_signal` if expanded is False, or in `e_d_signal` if
        expanded is True.

        The d_signal/e_d_signal, fmt, gain, and baseline fields must all be
        valid.

        If inplace is True, the dac will be performed inplace on the
        variable, the p_signal/e_p_signal attribute will be set, and the
        d_signal/e_d_signal field will be set to None.

        Parameters
        ----------
        expanded : bool, optional
            Whether to transform the `e_d_signal attribute` (True) or
            the `d_signal` attribute (False).
        return_res : int, optional
            The numpy array dtype of the returned signals. Options are: 64,
            32, 16, and 8, where the value represents the numpy int or float
            dtype. Note that the value cannot be 8 when physical is True
            since there is no float8 format.
        inplace : bool, optional
            Whether to automatically set the object's corresponding
            physical signal attribute and set the digital signal
            attribute to None (True), or to return the converted
            signal as a separate variable without changing the original
            digital signal attribute (False).

        Returns
        -------
        p_signal : ndarray, optional
            The physical conversion of the signal. Either a 2d numpy
            array or a list of 1d numpy arrays.

        Examples
        --------
        >>> import wfdb
        >>> record = wfdb.rdrecord('100', pn_dir='mitdb', sampto=1000,
        ...                        physical=False)
        >>> p_signal = record.dac()
        >>> record.dac(inplace=True)
        >>> record.adc(inplace=True)

        """
        from wfdb.io._read_model import _dac_values

        values = self.e_d_signal if expanded else self.d_signal
        physical = _dac_values(
            values, self.fmt, self.adc_gain, self.baseline, expanded, return_res
        )
        if inplace:
            if expanded:
                self.e_d_signal[:] = physical
                self.e_p_signal = self.e_d_signal
                self.e_d_signal = None
            else:
                self.p_signal = physical
                self.d_signal = None
            return None
        return physical

    def _calc_adc_gain_baseline(self, ch, minvals, maxvals):
        """Compute adc_gain and baseline parameters for a given channel.

        Parameters
        ----------
        ch: int
            The channel that the adc_gain and baseline are being computed for.
        minvals: list
            The minimum values for each channel.
        maxvals: list
            The maximum values for each channel.

        Returns
        -------
        adc_gain : float
            Calculated `adc_gain` value for a given channel.
        baseline : int
            Calculated `baseline` value for a given channel.

        Notes
        -----
        This is the mapping equation:
            `digital - baseline / adc_gain = physical`
            `physical * adc_gain + baseline = digital`

        The original WFDB library stores `baseline` as int32.
        Constrain abs(adc_gain) <= 2**31 == 2147483648.

        This function does carefully deal with overflow for calculated
        int32 `baseline` values, but does not consider over/underflow
        for calculated float `adc_gain` values.

        """
        # Get the minimum and maximum (valid) storage values
        dmin, dmax = _digi_bounds(self.fmt[ch])
        # add 1 because the lowest value is used to store nans
        dmin = dmin + 1

        pmin = minvals[ch]
        pmax = maxvals[ch]

        # Figure out digital samples used to store physical samples

        # If the entire signal is NAN, gain/baseline won't be used
        if np.isnan(pmin):
            adc_gain = 1
            baseline = 1
        # If the signal is just one value, store one digital value.
        elif pmin == pmax:
            if pmin == 0:
                adc_gain = 1
                baseline = 1
            else:
                # All digital values are +1 or -1. Keep adc_gain > 0
                adc_gain = abs(1 / pmin)
                baseline = 0
        # Regular varied signal case.
        else:
            # The equation is: p = (d - b) / g

            # Approximately, pmax maps to dmax, and pmin maps to
            # dmin. Gradient will be equal to, or close to
            # delta(d) / delta(p), since intercept baseline has
            # to be an integer.

            # Constraint: baseline must be between +/- 2**31
            adc_gain = (dmax - dmin) / (pmax - pmin)
            baseline = dmin - adc_gain * pmin

            # Make adjustments for baseline to be an integer
            # This up/down round logic of baseline is to ensure
            # there is no overshoot of dmax. Now pmax will map
            # to dmax or dmax-1 which is also fine.
            if pmin > 0:
                baseline = int(np.ceil(baseline))
            else:
                baseline = int(np.floor(baseline))

            # After baseline is set, adjust gain correspondingly.Set
            # the gain to map pmin to dmin, and p==0 to baseline.
            # In the case where pmin == 0 and dmin == baseline,
            # adc_gain is already correct. Avoid dividing by 0.
            if dmin != baseline:
                adc_gain = (dmin - baseline) / pmin
            elif pmin != 0:
                # pmin is less than one digital step from 0, so rounding
                # could put a sample outside [dmin, dmax]. Keep the whole
                # range inside it by mapping pmax to dmax.
                if pmin < 0:
                    baseline = dmin + 1
                adc_gain = (dmax - baseline) / pmax

        # Remap signal if baseline exceeds boundaries.
        # This may happen if pmax < 0
        if baseline > MAX_I32:
            # pmin maps to dmin, baseline maps to 2**31 - 1
            # pmax will map to a lower value than before
            adc_gain = (MAX_I32 - dmin) / abs(pmin)
            baseline = MAX_I32
        # This may happen if pmin > 0
        elif baseline < MIN_I32:
            # pmax maps to dmax, baseline maps to -2**31 + 1
            adc_gain = (dmax - MIN_I32) / pmax
            baseline = MIN_I32

        return adc_gain, baseline

    def calc_adc_params(self):
        """Compute adc_gain and baseline parameters for adc conversion.

        The parameters are computed from the physical signal and the fmts.

        Parameters
        ----------
        N/A

        Returns
        -------
        adc_gains : list
            List of calculated `adc_gain` values for each channel.
        baselines : list
            List of calculated `baseline` values for each channel

        """
        adc_gains = []
        baselines = []

        if self.p_signal is not None:
            if np.where(np.isinf(self.p_signal))[0].size:
                raise ValueError("Signal contains inf. Cannot perform adc.")

            # min and max ignoring nans, unless whole channel is NAN.
            # fmin/fmax behave like nanmin/nanmax without warning about
            # all-NaN channels. Copy as 64-bit float to avoid precision loss.
            minvals = np.fmin.reduce(self.p_signal, axis=0).astype("float64")
            maxvals = np.fmax.reduce(self.p_signal, axis=0).astype("float64")

            for ch in range(np.shape(self.p_signal)[1]):
                adc_gain, baseline = self._calc_adc_gain_baseline(ch, minvals, maxvals)
                adc_gains.append(adc_gain)
                baselines.append(baseline)

        elif self.e_p_signal is not None:
            minvals = []
            maxvals = []
            for ch in self.e_p_signal:
                # Copy as float for precise arithmetic
                minvals.append(float(np.fmin.reduce(ch)))
                maxvals.append(float(np.fmax.reduce(ch)))

            if any(math.isinf(x) for x in minvals + maxvals):
                raise ValueError("Signal contains inf. Cannot perform adc.")

            for ch, _ in enumerate(self.e_p_signal):
                adc_gain, baseline = self._calc_adc_gain_baseline(ch, minvals, maxvals)
                adc_gains.append(adc_gain)
                baselines.append(baseline)

        else:
            raise Exception("Must supply p_signal or e_p_signal to calc_adc_params")

        return (adc_gains, baselines)

    def _convert_dtype(self, physical, return_res, smooth_frames):
        """Convert the dtype of the signal.

        Parameters
        ----------
        physical : bool
            Specifies whether to return dtype in physical (float) units in the
            `p_signal` field (True), or digital (int) units in the `d_signal`
            field (False).
        return_res : int
            The numpy array dtype of the returned signals. Options are: 64,
            32, 16, and 8, where the value represents the numpy int or float
            dtype. Note that the value cannot be 8 when physical is True
            since there is no float8 format.
        smooth_frames : bool
            Used when reading records with signals having multiple samples
            per frame. Specifies whether to smooth the samples in signals
            with more than one sample per frame and return an (MxN) uniform
            numpy array as the `d_signal` or `p_signal` field (True), or to
            return a list of 1d numpy arrays containing every expanded
            sample as the `e_d_signal` or `e_p_signal` field (False).

        Returns
        -------
        N/A

        """
        if physical:
            return_dtype = "float" + str(return_res)
            if smooth_frames:
                current_dtype = self.p_signal.dtype
                if current_dtype != return_dtype:
                    self.p_signal = self.p_signal.astype(return_dtype, copy=False)
            else:
                for ch in range(self.n_sig):
                    if self.e_p_signal[ch].dtype != return_dtype:
                        self.e_p_signal[ch] = self.e_p_signal[ch].astype(
                            return_dtype, copy=False
                        )
        else:
            return_dtype = "int" + str(return_res)
            if smooth_frames:
                current_dtype = self.d_signal.dtype
                if current_dtype != return_dtype:
                    # Do not allow changing integer dtype to lower value due to
                    # over/underflow
                    if not np.can_cast(current_dtype, return_dtype, "safe"):
                        raise ValueError(
                            "Cannot convert digital samples to lower dtype. Risk of overflow/underflow."
                        )
                    self.d_signal = self.d_signal.astype(return_dtype, copy=False)
            else:
                for ch in range(self.n_sig):
                    current_dtype = self.e_d_signal[ch].dtype
                    if current_dtype != return_dtype:
                        # Do not allow changing integer dtype to lower value due to
                        # over/underflow
                        if not np.can_cast(current_dtype, return_dtype, "safe"):
                            raise ValueError(
                                "Cannot convert digital samples to lower dtype. Risk of overflow/underflow."
                            )
                        self.e_d_signal[ch] = self.e_d_signal[ch].astype(
                            return_dtype, copy=False
                        )
        return

    def calc_checksum(self, expanded=False):
        """Calculate the checksum(s) of the input signal.

        Parameters
        ----------
        expanded : bool, optional
            Whether to transform the `e_d_signal` attribute (True) or
            the `d_signal` attribute (False).

        Returns
        -------
        cs : list
            The resulting checksum-ed signal.

        """
        values = self.e_d_signal if expanded else self.d_signal
        return _digital_checksums(values, expanded=expanded)

    # Keep direct Record.wr_dat_files calls working without a write snapshot.
    def _write_dat_files_from_record(
        self, expanded=False, write_dir="", wfdb_archive=None, *, signal_snapshot=None
    ):
        """Write dat files from a Record without a prepared write snapshot."""
        # Get the set of dat files to be written, and
        # the channels to be written to each file.
        storage = signal_snapshot.storage if signal_snapshot is not None else None
        file_names, dat_channels = describe_list_indices(
            [channel.file_name for channel in storage]
            if storage is not None
            else self.file_name
        )

        def channel_value(field, channel):
            if storage is not None:
                return getattr(storage[channel], field)
            return getattr(self, field)[channel]

        # Get the fmt and byte offset corresponding to each dat file
        DAT_FMTS = {}
        dat_offsets = {}
        for fn in file_names:
            DAT_FMTS[fn] = channel_value("fmt", dat_channels[fn][0])

            # byte_offset may not be present
            if (
                signal_snapshot is not None
                and "byte_offset" not in signal_snapshot.present_fields
            ) or (signal_snapshot is None and self.byte_offset is None):
                dat_offsets[fn] = 0
            else:
                dat_offsets[fn] = channel_value("byte_offset", dat_channels[fn][0])

        # Write the dat files
        if expanded:
            for fn in file_names:
                wr_dat_file(
                    fn,
                    DAT_FMTS[fn],
                    None,
                    dat_offsets[fn],
                    True,
                    [self.e_d_signal[ch] for ch in dat_channels[fn]],
                    [
                        channel_value("samps_per_frame", ch) or 1
                        for ch in dat_channels[fn]
                    ],
                    write_dir=write_dir,
                    wfdb_archive=wfdb_archive,
                )
        else:
            dsig = self.d_signal
            for fn in file_names:
                wr_dat_file(
                    fn,
                    DAT_FMTS[fn],
                    dsig[:, dat_channels[fn][0] : dat_channels[fn][-1] + 1],
                    dat_offsets[fn],
                    write_dir=write_dir,
                    wfdb_archive=wfdb_archive,
                )

    def _wr_dat_files(
        self, expanded=False, write_dir="", wfdb_archive=None, *, signal_snapshot=None
    ):
        """Write each of the specified dat files.

        Parameters
        ----------
        expanded : bool, optional
            Whether to transform the `e_d_signal` attribute (True) or
            the `d_signal` attribute (False).
        write_dir : str, optional
            The directory to write the output file to.
        wfdb_archive : WFDBArchive, optional
            An open .wfdb archive to write the dat files to, instead of
            `write_dir`.

        Returns
        -------
        N/A

        """
        if signal_snapshot is None:
            return self._write_dat_files_from_record(
                expanded=expanded, write_dir=write_dir, wfdb_archive=wfdb_archive
            )
        values = self.e_d_signal if expanded else self.d_signal
        _write_dat_files(signal_snapshot, values, expanded, write_dir, wfdb_archive)

    def smooth_frames(self, sigtype="physical"):
        """Convert expanded signals with varying samples/frame to a uniform array.

        Parameters
        ----------
        sigtype (default='physical') : str
            Specifies whether to smooth the e_p_signal field ('physical'), or the
            e_d_signal field ('digital').

        Returns
        -------
        signal : ndarray
            Tranformed expanded signal into uniform signal.

        """
        from wfdb.io._read_model import _smooth_frame_values

        values = self.e_p_signal if sigtype == "physical" else self.e_d_signal
        return _smooth_frame_values(values, self.samps_per_frame, self.fmt, sigtype)

    wr_dats = deprecated_internal_method(_wr_dats)
    check_sig_cohesion = deprecated_internal_method(_check_sig_cohesion)
    calc_adc_gain_baseline = deprecated_internal_method(_calc_adc_gain_baseline)
    convert_dtype = deprecated_internal_method(_convert_dtype)
    wr_dat_files = deprecated_internal_method(_wr_dat_files)


# ------------------- Reading Signals -------------------#


def _rd_segment(
    file_name,
    dir_name,
    pn_dir,
    fmt,
    n_sig,
    sig_len,
    byte_offset,
    samps_per_frame,
    skew,
    init_value,
    sampfrom,
    sampto,
    channels,
    ignore_skew,
    no_file=False,
    sig_data=None,
    return_res=64,
    wfdb_archive=None,
):
    """Read the digital samples from a single segment record's associated dat file(s).

    Parameters
    ----------
    file_name : list
        The names of the dat files to be read.
    dir_name : str
        The full directory where the dat file(s) are located, if the dat
        file(s) are local.
    pn_dir : str
        The PhysioNet directory where the dat file(s) are located, if
        the dat file(s) are remote.
    fmt : list
        The formats of the dat files.
    n_sig : int
        The number of signals contained in the dat file.
    sig_len : int
        The signal length (per channel) of the dat file.
    byte_offset : int
        The byte offset of the dat file.
    samps_per_frame : list
        The samples/frame for each signal of the dat file.
    skew : list
        The skew for the signals of the dat file.
    init_value : list
        The initial value for each signal of the dat file.
    sampfrom : int
        The starting sample number to be read from the signals.
    sampto : int
        The final sample number to be read from the signals.
    ignore_skew : bool
        Used when reading records with at least one skewed signal.
        Specifies whether to apply the skew to align the signals in the
        output variable (False), or to ignore the skew field and load in
        all values contained in the dat files unaligned (True).
    no_file : bool, optional
        Used when using this function with just an array of signal data
        and no associated file to read the data from.
    sig_data : ndarray, optional
        The signal data that would normally be imported using the associated
        .dat and .hea files. Should only be used when no_file is set to True.
    return_res : int, optional
        The numpy array dtype of the returned signals. Options are: 64,
        32, 16, and 8, where the value represents the numpy int or float
        dtype. Note that the value cannot be 8 when physical is True
        since there is no float8 format.
    wfdb_archive : WFDBArchive, optional
        An open .wfdb archive to read the signal files from instead of
        `dir_name` or `pn_dir`.

    Returns
    -------
    signals : list
        The signals read from the dat file(s). Each signal is returned as a
        one-dimensional numpy array.

    Notes
    -----
    'channels', 'sampfrom', 'sampto', and 'ignore_skew' are user desired
    input fields. All other parameters are specifications of the segment.

    """
    # Check for valid inputs
    if no_file and sig_data is None:
        raise Exception("signal_dat empty: No signal data provided")

    # Avoid changing outer variables
    byte_offset = byte_offset[:]
    samps_per_frame = samps_per_frame[:]
    skew = skew[:]
    init_value = init_value[:]

    # Set defaults for empty fields
    for i in range(n_sig):
        if byte_offset[i] == None:
            byte_offset[i] = 0
        if samps_per_frame[i] == None:
            samps_per_frame[i] = 1
        if skew[i] == None:
            skew[i] = 0
        if init_value[i] == None:
            init_value[i] = 0

    # If skew is to be ignored, set all to 0
    if ignore_skew:
        skew = [0] * n_sig

    # Get the set of dat files, and the
    # channels that belong to each file.
    file_name, datchannel = describe_list_indices(file_name)

    # Some files will not be read depending on input channels.
    # Get the the wanted fields only.
    w_file_name = []  # one scalar per dat file
    w_fmt = {}  # one scalar per dat file
    w_byte_offset = {}  # one scalar per dat file
    w_samps_per_frame = {}  # one list per dat file
    w_skew = {}  # one list per dat file
    w_init_value = {}  # one list per dat file
    w_channel = {}  # one list per dat file

    for fn in file_name:
        # intersecting dat channels between the input channels and the channels of the
        # file
        idc = [c for c in datchannel[fn] if c in channels]

        # There is at least one wanted channel in the dat file
        if idc != []:
            w_file_name.append(fn)
            w_fmt[fn] = fmt[datchannel[fn][0]]
            w_byte_offset[fn] = byte_offset[datchannel[fn][0]]
            w_samps_per_frame[fn] = [samps_per_frame[c] for c in datchannel[fn]]
            w_skew[fn] = [skew[c] for c in datchannel[fn]]
            w_init_value[fn] = [init_value[c] for c in datchannel[fn]]
            w_channel[fn] = idc

    # Wanted dat channels, relative to the dat file itself
    r_w_channel = {}
    # The channels in the final output array that correspond to the read channels in
    # each dat file
    out_dat_channel = {}
    for fn in w_channel:
        r_w_channel[fn] = [c - min(datchannel[fn]) for c in w_channel[fn]]
        out_dat_channel[fn] = [channels.index(c) for c in w_channel[fn]]

    # Return each sample in signals with multiple samples/frame, without smoothing.
    # Return a list of numpy arrays for each signal.
    signals = [None] * len(channels)

    for fn in w_file_name:
        if w_fmt[fn] == "0":
            for channel in w_channel[fn]:
                output = channels.index(channel)
                count = (sampto - sampfrom) * samps_per_frame[channel]
                signals[output] = np.zeros(count, dtype=f"int{return_res}")
            continue
        # Read the selected channels in file order.
        datsignals = _rd_dat_signals(
            file_name=fn,
            dir_name=dir_name,
            pn_dir=pn_dir,
            fmt=w_fmt[fn],
            n_sig=len(datchannel[fn]),
            channels=r_w_channel[fn],
            sig_len=sig_len,
            byte_offset=w_byte_offset[fn],
            samps_per_frame=w_samps_per_frame[fn],
            skew=w_skew[fn],
            init_value=w_init_value[fn],
            sampfrom=sampfrom,
            sampto=sampto,
            no_file=no_file,
            sig_data=sig_data,
            wfdb_archive=wfdb_archive,
        )

        for output, values in zip(out_dat_channel[fn], datsignals, strict=True):
            signals[output] = values

    return signals


def _format8_prefix_sums(
    file_name,
    dir_name,
    pn_dir,
    byte_offset,
    samps_per_frame,
    sampfrom,
    wfdb_archive,
):
    """Sum preceding format-8 differences with bounded memory use."""
    tsamps_per_frame = sum(samps_per_frame)
    chunk_frames = max(1, _FORMAT8_PREFIX_CHUNK_BYTES // tsamps_per_frame)
    sums = np.zeros(len(samps_per_frame), dtype="int64")
    for first in range(0, sampfrom, chunk_frames):
        count = min(chunk_frames, sampfrom - first)
        differences = _rd_dat_file(
            file_name,
            dir_name,
            pn_dir,
            "8",
            byte_offset + first * tsamps_per_frame,
            count * tsamps_per_frame,
            wfdb_archive=wfdb_archive,
        ).reshape(count, tsamps_per_frame)
        offset = 0
        for channel, width in enumerate(samps_per_frame):
            sums[channel] += np.sum(
                differences[:, offset : offset + width], dtype="int64"
            )
            offset += width
    return sums


def _rd_dat_signals(
    file_name,
    dir_name,
    pn_dir,
    fmt,
    n_sig,
    sig_len,
    byte_offset,
    samps_per_frame,
    skew,
    init_value,
    sampfrom,
    sampto,
    no_file=False,
    sig_data=None,
    wfdb_archive=None,
    channels=None,
):
    """Read the requested signals from a WFDB dat file.

    Parameters
    ----------
    file_name : str
        The name of the dat file.
    dir_name : str
        The full directory where the dat file(s) are located, if the dat
        file(s) are local.
    pn_dir : str
        The PhysioNet directory where the dat file(s) are located, if
        the dat file(s) are remote.
    fmt : str
        The format of the dat file.
    n_sig : int
        The number of signals contained in the dat file.
    sig_len : int
        The signal length (per channel) of the dat file.
    byte_offset : int
        The byte offset of the dat file.
    samps_per_frame : list
        The samples/frame for each signal of the dat file.
    skew : list
        The skew for the signals of the dat file.
    init_value : list
        The initial value for each signal of the dat file.
    sampfrom : int
        The starting sample number to be read from the signals.
    sampto : int
        The final sample number to be read from the signals.
    no_file : bool, optional
        Used when using this function with just an array of signal data
        and no associated file to read the data from.
    sig_data : ndarray, optional
        The signal data that would normally be imported using the associated
        .dat and .hea files. Should only be used when no_file is set to True.
    wfdb_archive : WFDBArchive, optional
        An open .wfdb archive to read the signal files from instead of
        `dir_name` or `pn_dir`.
    channels : list, optional
        Indices relative to this file. By default, read every channel.

    Returns
    -------
    signal : ndarray, list
        The signals read from the dat file(s). Each signal is returned as a
        one-dimensional numpy array.

    Notes
    -----
    'channels', 'sampfrom', 'sampto', and 'ignore_skew' are user desired
    input fields. All other parameters are specifications of the segment.

    """
    # Check for valid inputs
    if no_file and sig_data is None:
        raise Exception("signal_dat empty: No signal data provided")

    # Total number of samples per frame
    tsamps_per_frame = sum(samps_per_frame)
    # The signal length to read (per channel)
    read_len = sampto - sampfrom
    # Format 8 stores differences, so a window needs their sum before its
    # first frame. The WFDB C rdsamp seeks directly and restarts from initval
    # for a later window; that differs from slicing a full read. We retain the
    # actual samples by reading the prefix in bounded chunks.
    prefix_sums = (
        _format8_prefix_sums(
            file_name,
            dir_name,
            pn_dir,
            byte_offset,
            samps_per_frame,
            sampfrom,
            wfdb_archive,
        )
        if fmt == "8" and sampfrom > 0 and not no_file
        else None
    )

    # A skewed channel may need frames beyond the header's declared length.
    # Only complete frames present in the file can supply those samples.
    available_frames = sig_len
    if max(skew) > 0 and not no_file and fmt not in COMPRESSED_FMTS:
        available_frames = _infer_sig_len(
            file_name,
            fmt,
            tsamps_per_frame,
            byte_offset,
            dir_name,
            pn_dir,
            wfdb_archive,
        )

    # Calculate parameters used to read and process the dat file
    (
        start_byte,
        n_read_samples,
        block_floor_samples,
        extra_flat_samples,
        nan_replace,
    ) = _dat_read_params(
        fmt, available_frames, byte_offset, skew, tsamps_per_frame, sampfrom, sampto
    )

    # Number of bytes to be read from the dat file
    total_read_bytes = _required_byte_num("read", fmt, n_read_samples)

    # Total samples to be processed in intermediate step. Includes extra
    # padded samples beyond dat file
    total_process_samples = n_read_samples + extra_flat_samples

    # Total number of bytes to be processed in intermediate step.
    total_process_bytes = _required_byte_num("read", fmt, total_process_samples)

    # Get the intermediate bytes or samples to process. Bit of a
    # discrepancy. Recall special formats load uint8 bytes, other formats
    # already load samples.

    # Read values from dat file. Append bytes/samples if needed.
    if no_file:
        data_to_read = sig_data
    elif fmt in COMPRESSED_FMTS:
        data_to_read = _rd_compressed_file(
            file_name=file_name,
            dir_name=dir_name,
            pn_dir=pn_dir,
            fmt=fmt,
            sample_offset=byte_offset,
            n_sig=n_sig,
            samps_per_frame=samps_per_frame,
            start_frame=sampfrom,
            end_frame=sampto,
            wfdb_archive=wfdb_archive,
        )
    elif (
        channels is not None
        and len(channels) < n_sig
        and fmt in ("16", "61", "32")
        and not any(skew)
        and pn_dir is None
    ):
        # These samples are already in their final digital format on disk.
        with _open_dat_file(file_name, dir_name, wfdb_archive) as fp:
            fp.seek(start_byte)
            selected = _read_selected_channels(
                fp, fmt, read_len, samps_per_frame, channels
            )
        if selected is not None:
            return selected
        # Report a short read with the same file and header sizes as a full read.
        data_to_read = None
    else:
        data_to_read = _rd_dat_file(
            file_name,
            dir_name,
            pn_dir,
            fmt,
            start_byte,
            n_read_samples,
            wfdb_archive=wfdb_archive,
        )

    # A signal file that ends before the frames the header declares is a broken
    # record. Name the file and both sizes rather than letting a NumPy error
    # escape from the reshape below.
    if (
        not no_file
        and fmt not in COMPRESSED_FMTS
        and (
            data_to_read is None
            or data_to_read.nbytes < total_read_bytes
            # A skewed channel can need frames beyond sampto, which the file may
            # lack without that showing up as a short read.
            or available_frames < sampto
        )
    ):
        file_size = _dat_file_size(file_name, dir_name, pn_dir, wfdb_archive)
        needed_bytes = max(
            (byte_offset or 0)
            + _required_byte_num("read", fmt, sig_len * tsamps_per_frame),
            start_byte + total_read_bytes,
        )
        raise ValueError(
            f"Signal file '{file_name}' is {file_size} bytes, but the header "
            f"needs {needed_bytes} bytes for its {sig_len} frames of format "
            f"{fmt}. The file ends early."
        )

    if extra_flat_samples:
        if fmt in UNALIGNED_FMTS:
            # Extra number of bytes to append onto the bytes read from
            # the dat file.
            n_extra_bytes = total_process_bytes - total_read_bytes

            sig_data = np.concatenate(
                (
                    data_to_read,
                    np.zeros(n_extra_bytes, dtype=np.dtype(DATA_LOAD_TYPES[fmt])),
                )
            )
        else:
            sig_data = np.concatenate(
                (
                    data_to_read,
                    np.zeros(extra_flat_samples, dtype=np.dtype(DATA_LOAD_TYPES[fmt])),
                )
            )
    else:
        sig_data = data_to_read

    # Finish processing the read data into proper samples if not already

    # For unaligned fmts, turn the uint8 blocks into actual samples
    if fmt in UNALIGNED_FMTS:
        sig_data = _blocks_to_samples(sig_data, total_process_samples, fmt)
        # Remove extra leading sample read within the byte block if any
        if block_floor_samples:
            sig_data = sig_data[block_floor_samples:]

    # Adjust samples values for byte offset formats
    if fmt in OFFSET_FMTS:
        if fmt == "80":
            sig_data = (sig_data.astype("int16") - 128).astype("int8")
        elif fmt == "160":
            sig_data = (sig_data.astype("int32") - 32768).astype("int16")

    # For format 8, convert sample differences to absolute samples using the
    # initial value and the sum of preceding differences in each channel.
    if fmt == "8":
        dif_frames = sig_data.reshape(-1, tsamps_per_frame)
        abs_frames = np.empty(dif_frames.shape, dtype="int32")
        ch_start = 0
        for ch in range(n_sig):
            ch_end = ch_start + samps_per_frame[ch]
            # Extract sample differences as a 2D array
            ch_dif_signal = dif_frames[:, ch_start:ch_end]
            # Convert to a 1D array of absolute samples
            ch_abs_signal = ch_dif_signal.cumsum(dtype=abs_frames.dtype)
            ch_abs_signal += init_value[ch] + (
                0 if prefix_sums is None else prefix_sums[ch]
            )
            # Transfer to the output array
            ch_abs_signal = ch_abs_signal.reshape(ch_dif_signal.shape)
            abs_frames[:, ch_start:ch_end] = ch_abs_signal
            ch_start = ch_end
        sig_data = abs_frames.reshape(-1)

    # At this point, dtype of sig_data is the minimum integer format
    # required for storing the final digital samples.

    # List of 1d numpy arrays
    signal = []
    # Transfer over samples
    sig_frames = sig_data.reshape(-1, tsamps_per_frame)
    ch_start = 0
    for ch in range(n_sig):
        ch_end = ch_start + samps_per_frame[ch]
        ch_signal = sig_frames[:, ch_start:ch_end].reshape(-1)
        signal.append(ch_signal)
        ch_start = ch_end
    # Skew the signal
    signal = _skew_sig(signal, skew, n_sig, read_len, fmt, nan_replace, samps_per_frame)

    # Integrity check of signal shape after reading
    _check_sig_dims(signal, read_len, n_sig, samps_per_frame)

    return signal if channels is None else [signal[ch] for ch in channels]


def _dat_read_params(
    fmt, available_frames, byte_offset, skew, tsamps_per_frame, sampfrom, sampto
):
    """Calculate the parameters to read and process a dat file.

    The parameters depend on the file layout and the desired sample range.

    Parameters
    ----------
    fmt : str
        The format of the dat file.
    available_frames : int
        The number of complete frames in the dat file.
    byte_offset : int
        The byte offset of the dat file.
    skew : list
        The skew for the signals of the dat file.
    tsamps_per_frame : int
        The total samples/frame for all channels of the dat file.
    sampfrom : int
        The starting sample number to be read from the signals.
    sampto : int
        The final sample number to be read from the signals.

    Returns
    -------
    start_byte : int
        The starting byte to read the dat file from. Always points to
        the start of a byte block for special formats.
    n_read_samples : int
        The number of flat samples to read from the dat file.
    block_floor_samples : int
        The extra samples read prior to the first desired sample, for
        special formats, in order to ensure entire byte blocks are read.
    extra_flat_samples : int
        The extra samples desired beyond what is contained in the file.
    nan_replace : list
        The number of samples to replace with NAN at the end of each
        signal, due to skew wanting samples beyond the file.

    Notes
    -----
    available_frames=100, t = 4 (total samples/frame), skew = [0, 2, 4, 5]
    sampfrom=0, sampto=100 --> read_len = 100, n_sampread = 100*t, extralen = 5,
    nan_replace = [0, 2, 4, 5]
    sampfrom=50, sampto=100 --> read_len = 50, n_sampread = 50*t, extralen = 5,
    nan_replace = [0, 2, 4, 5]
    sampfrom=0, sampto=50 --> read_len = 50, n_sampread = 55*t, extralen = 0,
    nan_replace = [0, 0, 0, 0]
    sampfrom=95, sampto=99 --> read_len = 4, n_sampread = 5*t, extralen = 4,
    nan_replace = [0, 1, 3, 4]

    """
    # First flat sample number to read (if all channels were flattened)
    start_flat_sample = sampfrom * tsamps_per_frame

    # Read the requested tail only as far as the complete frames on disk.
    desired_end = sampto + max(skew)
    read_end = min(desired_end, max(sampfrom, available_frames))
    end_flat_sample = read_end * tsamps_per_frame
    extra_flat_samples = (desired_end - read_end) * tsamps_per_frame

    # Adjust the starting sample number to read from start of blocks for special fmts.
    # Keep track of how many preceeding samples are read, to be discarded later.
    if fmt == "212":
        # Samples come in groups of 2, in 3 byte blocks
        block_floor_samples = start_flat_sample % 2
        start_flat_sample = start_flat_sample - block_floor_samples
    elif fmt in ["310", "311"]:
        # Samples come in groups of 3, in 4 byte blocks
        block_floor_samples = start_flat_sample % 3
        start_flat_sample = start_flat_sample - block_floor_samples
    else:
        block_floor_samples = 0

    # The starting byte to read from
    start_byte = byte_offset + int(start_flat_sample * BYTES_PER_SAMPLE[fmt])

    # The number of samples to read
    n_read_samples = end_flat_sample - start_flat_sample

    # The number of samples to replace with NAN at the end of each signal
    # due to skew wanting samples beyond the file
    nan_replace = [
        min(sampto - sampfrom, max(0, sampto + s - available_frames)) for s in skew
    ]

    return (
        start_byte,
        n_read_samples,
        block_floor_samples,
        extra_flat_samples,
        nan_replace,
    )


def _required_byte_num(mode, fmt, n_samp):
    """Determine how many signal bytes to read or write for some samples.

    This applies to a dat file.

    Parameters
    ----------
    mode : str
        Whether the file is to be read or written: 'read' or 'write'.
    fmt : str
        The WFDB dat format.
    n_samp : int
        The number of samples wanted.

    Returns
    -------
    n_bytes : int
        The number of bytes required to read or write the file.

    Notes
    -----
    Read and write require the same number in most cases. An exception
    is fmt 311 for n_extra==2.

    """
    if fmt == "212":
        n_bytes = math.ceil(n_samp * 1.5)
    elif fmt in ["310", "311"]:
        n_extra = n_samp % 3

        if n_extra == 2:
            if fmt == "310":
                n_bytes = util.upround(n_samp * 4 / 3, 4)
            # 311
            else:
                if mode == "read":
                    n_bytes = math.ceil(n_samp * 4 / 3)
                # Have to write more bytes for WFDB c to work
                else:
                    n_bytes = util.upround(n_samp * 4 / 3, 4)
        # 0 or 1
        else:
            n_bytes = math.ceil(n_samp * 4 / 3)
    else:
        n_bytes = n_samp * BYTES_PER_SAMPLE[fmt]

    return int(n_bytes)


def _open_dat_file(file_name, dir_name, wfdb_archive):
    """Open a signal file from an archive, local directory or cloud URI."""
    if wfdb_archive is not None:
        return wfdb_archive.open(file_name)
    return _coreio._fsspec_open(_coreio._join_path(dir_name, file_name), "rb")


def _read_selected_channels(fp, fmt, n_frames, samps_per_frame, channels):
    """Copy selected channels from whole frames, returning None on a short read."""
    dtype = np.dtype(DATA_LOAD_TYPES[fmt])
    offsets = np.cumsum([0, *samps_per_frame]).tolist()
    width = offsets[-1]
    chunk_frames = max(1, _SELECTED_CHUNK_BYTES // (width * dtype.itemsize))
    outputs = [np.empty((n_frames, samps_per_frame[ch]), dtype) for ch in channels]
    for start in range(0, n_frames, chunk_frames):
        stop = min(start + chunk_frames, n_frames)
        count = (stop - start) * width
        block = util.fromfile(fp, dtype=dtype, count=count)
        if block.size != count:
            return None
        frames = block.reshape(-1, width)
        for ch, output in zip(channels, outputs, strict=True):
            output[start:stop] = frames[:, offsets[ch] : offsets[ch + 1]]
        del frames, block
    return [output.reshape(-1) for output in outputs]


def _rd_dat_file(
    file_name, dir_name, pn_dir, fmt, start_byte, n_samp, wfdb_archive=None
):
    """Read data from a dat file, either local or remote, into a 1d numpy array.

    This is the lowest level dat reading function (along with
    `_stream_dat` which this function may call), and is called by
    `_rd_dat_signals`.

    Parameters
    ----------
    file_name : str
        The name of the dat file.
    dir_name : str
        The full directory where the dat file(s) are located, if the dat
        file(s) are local or in the cloud.
    pn_dir : str
        The PhysioNet directory where the dat file(s) are located, if
        the dat file(s) are on a PhysioNet server.
    fmt : str
        The format of the dat file.
    start_byte : int
        The starting byte number to read from.
    n_samp : int
        The total number of samples to read. Does NOT need to create
        whole blocks for special format. Any number of samples should be
        readable.
    wfdb_archive : WFDBArchive, optional
        An open .wfdb archive to read the signal files from instead of
        `dir_name` or `pn_dir`.

    Returns
    -------
    sig_data : ndarray
        The data read from the dat file. The dtype varies depending on
        fmt. Byte aligned fmts are read in their final required format.
        Unaligned formats are read as uint8 to be further processed.

    Notes
    -----
    'channels', 'sampfrom', 'sampto', 'smooth_frames', and 'ignore_skew'
    are user desired input fields. All other parameters are
    specifications of the segment.

    """
    # element_count is the number of elements to read using np.fromfile
    # for local files
    # byte_count is the number of bytes to read for streaming files
    if fmt == "212":
        byte_count = _required_byte_num("read", "212", n_samp)
        element_count = byte_count
    elif fmt in ["310", "311"]:
        byte_count = _required_byte_num("read", fmt, n_samp)
        element_count = byte_count
    elif fmt == "24":
        byte_count = n_samp * 3
        element_count = byte_count
    else:
        element_count = n_samp
        byte_count = n_samp * BYTES_PER_SAMPLE[fmt]

    if wfdb_archive is not None or pn_dir is None:
        with _open_dat_file(file_name, dir_name, wfdb_archive) as fp:
            fp.seek(start_byte)
            sig_data = util.fromfile(
                fp, dtype=np.dtype(DATA_LOAD_TYPES[fmt]), count=element_count
            )

    # Stream dat file from PhysioNet
    else:
        # check to make sure a cloud path isn't being passed under pn_dir
        if any(pn_dir.startswith(proto) for proto in READ_URI_PROTOCOLS):
            raise ValueError(
                "Cloud paths should be passed under record_name, not under pn_dir"
            )

        dtype_in = np.dtype(DATA_LOAD_TYPES[fmt])
        sig_data = download._stream_dat(
            file_name, pn_dir, byte_count, start_byte, dtype_in
        )

    return sig_data


def _blocks_to_samples(sig_data, n_samp, fmt):
    """Convert uint8 blocks into signal samples for unaligned dat formats.

    Parameters
    ----------
    sig_data : ndarray
        The uint8 data blocks.
    n_samp : int
        The number of samples contained in the bytes.
    fmt : list
        The formats of the dat files.

    Returns
    -------
    sig : ndarray
        The numpy array of digital samples.

    """
    if fmt == "212":
        # The middle byte of each triplet holds the high four bits of two
        # samples. An unpaired final sample uses only the lower nibble.
        sig = np.empty(n_samp, dtype="int16")
        high = sig_data[1::3]
        sig[0::2] = high
        np.right_shift(high[: n_samp // 2], 4, out=sig[1::2])

        # Move the sign bit to bit 15, then sign-extend the high nibble
        # into place before filling in the low bytes.
        sig <<= 12
        sig >>= 4
        sig[0::2] |= sig_data[0::3]
        sig[1::2] |= sig_data[2::3]

    elif fmt == "310":
        sig_data = sig_data.astype("int16")
        sig = np.zeros(n_samp, dtype="int16")

        # One sample triplet is stored in one byte quartet
        # First sample is 7 msb of first byte and 3 lsb of second byte.
        sig[0::3] = (sig_data[0::4] >> 1)[0 : len(sig[0::3])] + 128 * np.bitwise_and(
            sig_data[1::4], 0x07
        )[0 : len(sig[0::3])]
        # Second signal is 7 msb of third byte and 3 lsb of forth byte
        sig[1::3] = (sig_data[2::4] >> 1)[0 : len(sig[1::3])] + 128 * np.bitwise_and(
            sig_data[3::4], 0x07
        )[0 : len(sig[1::3])]
        # Third signal is 5 msb of second byte and 5 msb of forth byte
        sig[2::3] = (
            np.bitwise_and((sig_data[1::4] >> 3), 0x1F)[0 : len(sig[2::3])]
            + 32 * np.bitwise_and(sig_data[3::4] >> 3, 0x1F)[0 : len(sig[2::3])]
        )

        # Loaded values as un_signed. Convert to 2's complement form:
        # values > 2^9-1 are negative.
        sig[sig > 511] -= 1024

    elif fmt == "311":
        sig_data = sig_data.astype("int16")
        sig = np.zeros(n_samp, dtype="int16")

        # One sample triplet is stored in one byte quartet
        # First sample is first byte and 2 lsb of second byte.
        sig[0::3] = (
            sig_data[0::4][0 : len(sig[0::3])]
            + 256 * np.bitwise_and(sig_data[1::4], 0x03)[0 : len(sig[0::3])]
        )
        # Second sample is 6 msb of second byte and 4 lsb of third byte
        sig[1::3] = (sig_data[1::4] >> 2)[0 : len(sig[1::3])] + 64 * np.bitwise_and(
            sig_data[2::4], 0x0F
        )[0 : len(sig[1::3])]
        # Third sample is 4 msb of third byte and 6 msb of forth byte
        sig[2::3] = (sig_data[2::4] >> 4)[0 : len(sig[2::3])] + 16 * np.bitwise_and(
            sig_data[3::4], 0x7F
        )[0 : len(sig[2::3])]

        # Loaded values as un_signed. Convert to 2's complement form.
        # Values > 2^9-1 are negative.
        sig[sig > 511] -= 1024

    elif fmt == "24":
        # The following is equivalent to:
        #   sig = (sig_data[2::3].view('int8').astype('int32') * 65536
        #          + sig_data[1::3].astype('uint16') * 256
        #          + sig_data[0::3])

        # Treat the high byte as signed and shift it by 16 bits.
        sig = np.left_shift(sig_data[2::3].view("int8"), 16, dtype="int32")

        # Directly copy the low and middle bytes.
        if sys.byteorder == "little":
            sig.view("uint8")[0::4] = sig_data[0::3]
            sig.view("uint8")[1::4] = sig_data[1::3]
        elif sys.byteorder == "big":
            sig.view("uint8")[3::4] = sig_data[0::3]
            sig.view("uint8")[2::4] = sig_data[1::3]
        else:
            raise NotImplementedError

    return sig


class _FlacSource:
    """A binary file for soundfile to read, used as a context manager.

    soundfile ignores errors raised by the file it reads, and then fails with an
    unrelated error. This keeps the first error, and raises it on leaving the
    context.

    Parameters
    ----------
    fp : file
        The open file.

    """

    def __init__(self, fp):
        self._fp = fp
        self._error = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self._error is not None:
            raise self._error

    def _call(self, method, *args):
        """Call a method of the file, or return 0 once there is an error."""
        if self._error is None:
            try:
                return getattr(self._fp, method)(*args)
            # cffi swallows exceptions raised in soundfile's callbacks, even
            # KeyboardInterrupt, so keep any of them to raise afterwards
            except BaseException as e:
                self._error = e
        return 0

    def read(self, size=-1):
        return self._call("read", size) or b""

    def readinto(self, buffer):
        return self._call("readinto", buffer)

    def seek(self, offset, whence=os.SEEK_SET):
        return self._call("seek", offset, whence)

    def tell(self):
        return self._call("tell")


class _RemoteFlacFile(io.RawIOBase):
    """A remote file read in blocks of a size that suits the samples requested.

    By default, fsspec reads 5 MB or more at a time, however few samples are
    needed. The last two blocks are kept, since the decoder also seeks backward
    a little. If an HTTP server can't send part of a file, the whole file that
    it sends instead is kept.

    Parameters
    ----------
    fs : fsspec.AbstractFileSystem
        The filesystem.
    path : str
        The path of the file in the filesystem.
    n_bytes : int
        The size in bytes, before compression, of the samples to read.

    """

    def __init__(self, fs, path, n_bytes):
        self._fs = fs
        self._path = path
        self._position = 0
        self._blocks = {}
        self._file = None
        if path.startswith(("https://", "http://")):
            # An open HTTP file can't be used if the server sends whole files
            self._size = fs.size(path)
        else:
            # An open S3 file raises an error if the object is replaced
            self._file = fs.open(path, "rb", cache_type="none")
            self._size = self._file.size
        if not self._size:
            # An HTTP server may not give the size
            self._keep_whole(self._fetch())
        elif n_bytes >= self._size:
            # This can be most of the file, so take few requests
            self._block_size = MAX_FLAC_BLOCK_SIZE
        else:
            # The decoder reads from a few places to find the first sample, so
            # a block is a small part of the samples requested
            self._block_size = min(
                max(n_bytes // 8, MIN_FLAC_BLOCK_SIZE), MAX_FLAC_BLOCK_SIZE
            )

    def close(self):
        if self._file is not None:
            self._file.close()
        super().close()

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self._position

    def seek(self, offset, whence=os.SEEK_SET):
        if whence == os.SEEK_CUR:
            offset += self._position
        elif whence == os.SEEK_END:
            offset += self._size
        if offset < 0:
            raise ValueError(f"cannot seek to byte {offset} of {self._path}")
        self._position = offset
        return offset

    def readinto(self, buffer):
        n_read = 0
        while n_read < len(buffer) and self._position < self._size:
            number, start = divmod(self._position, self._block_size)
            block = self._read_block(number)
            if block is None:
                # The whole file is now one block
                continue
            data = block[start : start + len(buffer) - n_read]
            buffer[n_read : n_read + len(data)] = data
            n_read += len(data)
            self._position += len(data)
        return n_read

    def _fetch(self, start=0, end=None):
        """Download a range of bytes, or the whole file."""
        if self._file is None:
            return self._fs.cat_file(self._path, start=start or None, end=end)
        self._file.seek(start)
        return self._file.read(-1 if end is None else end - start)

    def _keep_whole(self, data):
        """Use the whole file as the only block."""
        self._size = len(data)
        self._block_size = max(len(data), 1)
        self._blocks = {0: data}

    def _read_block(self, number):
        """Return a block, and keep it in place of the older of the last two."""
        if number not in self._blocks:
            offset = number * self._block_size
            end = min(offset + self._block_size, self._size)
            parts = []
            while offset < end:
                data = self._fetch(start=offset, end=end)
                if len(data) > end - offset and (
                    not self._blocks or len(data) == self._size
                ):
                    # The server ignored the range. The size it gave can be
                    # wrong, but not if parts of the file are already read.
                    self._keep_whole(data)
                    return None
                if len(data) > end - offset or len(data) < min(
                    end - offset, MIN_FLAC_RESPONSE_SIZE
                ):
                    raise OSError(
                        f"requested {end - offset} bytes of {self._path} and "
                        f"received {len(data)}"
                    )
                # A server may send less than the range requested
                parts.append(data)
                offset += len(data)
            if len(self._blocks) == 2:
                del self._blocks[next(iter(self._blocks))]
            self._blocks[number] = b"".join(parts)
        return self._blocks[number]


def _rd_compressed_file(
    file_name,
    dir_name,
    pn_dir,
    fmt,
    sample_offset,
    n_sig,
    samps_per_frame,
    start_frame,
    end_frame,
    wfdb_archive=None,
):
    """Read data from a compressed file into a 1D numpy array.

    Parameters
    ----------
    file_name : str
        The name of the signal file.
    dir_name : str
        The full directory where the signal file is located, if this
        is a local or cloud path. This argument is ignored if `pn_dir`
        is not None.
    pn_dir : str or None
        The PhysioNet database directory where the signal file is located.
    fmt : str
        The format code of the signal file.
    sample_offset : int
        The sample number in the signal file corresponding to sample 0 of
        the WFDB record.
    n_sig : int
        The number of signals in the file.
    samps_per_frame : list
        The number of samples per frame for each signal in the file.
    start_frame : int
        The starting frame number to read.
    end_frame : int
        The ending frame number to read.
    wfdb_archive : WFDBArchive, optional
        An open .wfdb archive to read the signal files from instead of
        `dir_name` or `pn_dir`.

    Returns
    -------
    signal : ndarray
        The data read from the signal file.  This is a one-dimensional
        array in the same order the samples would be stored in a binary
        signal file; `signal[(i*n_sig+j)*samps_per_frame[0]+k]` is sample
        number `i*samps_per_frame[0]+k` of signal `j`.

    Notes
    -----
    Converting the output array into "dat file order" here is inefficient,
    but necessary to match the behavior of _rd_dat_file.  It would be
    better to reorganize _rd_dat_signals to make the reshaping unnecessary.

    """
    import soundfile

    if any(spf != samps_per_frame[0] for spf in samps_per_frame):
        raise ValueError(
            "All channels in a FLAC signal file must have the same "
            "sampling rate and samples per frame"
        )

    if wfdb_archive is not None:
        open_file = wfdb_archive.open(file_name)
    else:
        if pn_dir is None:
            file_name = _coreio._join_path(dir_name, file_name)
        open_file = _coreio._open_file(pn_dir, file_name, "rb")
        if pn_dir is None and file_name.startswith(FLAC_BLOCK_PROTOCOLS):
            n_samples = (end_frame - start_frame) * samps_per_frame[0] * n_sig
            sample_size = (int(fmt) - 500) // 8
            open_file = _RemoteFlacFile(
                open_file.fs, open_file.path, n_samples * sample_size
            )

    with open_file as fp, _FlacSource(fp) as source:
        # Files opened by some fsspec filesystems have no name
        name = getattr(fp, "name", file_name)
        signature = source.read(4)
        if signature != b"fLaC":
            raise ValueError(f"{name} is not a FLAC file")
        source.seek(0)

        with soundfile.SoundFile(source) as sf:
            # Determine the actual resolution of the FLAC stream and the
            # data type will use when reading it.  Note that soundfile
            # doesn't support int8.
            if sf.subtype == "PCM_S8":
                format_bits = 8
                read_dtype = "int16"
            elif sf.subtype == "PCM_16":
                format_bits = 16
                read_dtype = "int16"
            elif sf.subtype == "PCM_24":
                format_bits = 24
                read_dtype = "int32"
            else:
                raise ValueError(f"unknown subtype in {name} ({sf.subtype})")

            max_bits = int(fmt) - 500
            if format_bits > max_bits:
                raise ValueError(
                    f"wrong resolution in {name} "
                    f"({format_bits}, expected <= {max_bits})"
                )

            if sf.channels != n_sig:
                raise ValueError(
                    f"wrong number of channels in {name} "
                    f"({sf.channels}, expected {n_sig})"
                )

            # Read the samples.
            start_samp = start_frame * samps_per_frame[0]
            end_samp = end_frame * samps_per_frame[0]
            sf.seek(start_samp + sample_offset)

            # We could do this:
            #  sig_data = sf.read(end_samp - start_samp, dtype=read_dtype)
            # However, sf.read fails for huge blocks (over 2**24 total
            # samples) due to a bug in libsndfile:
            # https://github.com/libsndfile/libsndfile/issues/431
            # So read the data in chunks instead.
            n_samp = end_samp - start_samp
            sig_data = np.empty((n_samp, n_sig), dtype=read_dtype)
            CHUNK_SIZE = 1024 * 1024
            for chunk_start in range(0, n_samp, CHUNK_SIZE):
                chunk_end = chunk_start + CHUNK_SIZE
                chunk_data = sf.read(out=sig_data[chunk_start:chunk_end])
                samples_read = chunk_data.shape[0]
                if samples_read != CHUNK_SIZE:
                    sig_data = sig_data[: chunk_start + samples_read]
                    break

            # If we read an 8-bit stream as int16 or a 24-bit stream as
            # int32, soundfile shifts each sample left by 8 bits.  We
            # want to undo this shift (and, in the case of 8-bit data,
            # convert to an int8 array.)
            if format_bits == 8:
                # np.right_shift(sig_data, 8, dtype='int8') doesn't work.
                # This seems wrong, but the numpy documentation is unclear.
                sig_data2 = np.empty(sig_data.shape, dtype="int8")
                sig_data = np.right_shift(sig_data, 8, out=sig_data2)
            elif format_bits == 24:
                # Shift 32-bit array in-place.
                np.right_shift(sig_data, 8, out=sig_data)

    # Suppose we have 3 channels and 2 samples per frame.  The array
    # returned by sf.read looks like this:
    #
    #          channel 0   channel 1    channel 2
    # time 0   [0,0]       [0,1]        [0,2]
    # time 1   [1,0]       [1,1]        [1,2]
    # time 2   [2,0]       [2,1]        [2,2]
    # time 3   [3,0]       [3,1]        [3,2]
    #
    # We reshape this first into the following:
    #
    #          channel 0   channel 1    channel 2
    # time 0   [0,0,0]     [0,0,1]      [0,0,2]
    # time 1   [0,1,0]     [0,1,1]      [0,1,2]
    # time 2   [1,0,0]     [1,0,1]      [1,0,2]
    # time 3   [1,1,0]     [1,1,1]      [1,1,2]
    #
    # Then we transpose axes 1 and 2:
    #
    #          channel 0   channel 1    channel 2
    # time 0   [0,0,0]     [0,1,0]      [0,2,0]
    # time 1   [0,0,1]     [0,1,1]      [0,2,1]
    # time 2   [1,0,0]     [1,1,0]      [1,2,0]
    # time 3   [1,0,1]     [1,1,1]      [1,2,1]
    #
    # Then when we reshape the array to 1D, the result is in dat file
    # order:
    #
    #          channel 0   channel 1    channel 2
    # time 0   [0]         [2]          [4]
    # time 1   [1]         [3]          [5]
    # time 2   [6]         [8]          [10]
    # time 3   [7]         [9]          [11]

    sig_data = sig_data.reshape(-1, samps_per_frame[0], n_sig)
    sig_data = sig_data.transpose(0, 2, 1)
    return sig_data.reshape(-1)


def _skew_sig(sig, skew, n_sig, read_len, fmt, nan_replace, samps_per_frame=None):
    """Skew the signal, insert nans, and shave off end of array if needed.

    Parameters
    ----------
    sig : ndarray
        The original signal.
    skew : list
        List of samples to skew for each signal.
    n_sig : int
        The number of signals.
    read_len : int
        The total number of samples: Calculated by `sampto - sampfrom`
    fmt : list
        The formats of the dat files.
    nan_replace : list
        The indices to replace values with NAN.
    samps_per_frame : list, optional
        The number of samples of the orignal signal per channel.

    Returns
    -------
    sig : ndarray
        The new skewed and trimmed signal.

    Notes
    -----
    `fmt` is just for the correct NAN value.
    `samps_per_frame` is only used for skewing expanded signals.

    """
    if max(skew) > 0:
        # Expanded frame samples. List of arrays.
        if isinstance(sig, list):
            # Shift the channel samples
            for ch in range(n_sig):
                if skew[ch] > 0:
                    start = skew[ch] * samps_per_frame[ch]
                    length = read_len * samps_per_frame[ch]
                    sig[ch][:length] = sig[ch][start : start + length]

            # Shave off the extra signal length at the end
            for ch in range(n_sig):
                sig[ch] = sig[ch][: read_len * samps_per_frame[ch]]

            # Insert nans where skewed signal overran dat file
            for ch in range(n_sig):
                if nan_replace[ch] > 0:
                    count = nan_replace[ch] * samps_per_frame[ch]
                    # Format 8 has no reserved missing value. The modern reader
                    # carries this tail in its mask; zero is only a placeholder.
                    marker = _digi_nan(fmt)
                    sig[ch][-count:] = 0 if marker is None else marker
        # Uniform array
        else:
            # Shift the channel samples
            for ch in range(n_sig):
                if skew[ch] > 0:
                    sig[:read_len, ch] = sig[skew[ch] : skew[ch] + read_len, ch]
            # Shave off the extra signal length at the end
            sig = sig[:read_len, :]

            # Insert nans where skewed signal overran dat file
            for ch in range(n_sig):
                if nan_replace[ch] > 0:
                    marker = _digi_nan(fmt)
                    sig[-nan_replace[ch] :, ch] = 0 if marker is None else marker

    return sig


def _check_sig_dims(sig, read_len, n_sig, samps_per_frame):
    """Integrity check of a signal's shape after reading.

    Parameters
    ----------
    sig : ndarray
        The original signal.
    read_len : int
        The signal length to read per channel. Calculated
        by `sampto - sampfrom`.
    n_sig : int
        The number of signals.
    samps_per_frame : list
        The number of samples of the orignal signal per channel.

    Returns
    -------
    N/A

    """
    if isinstance(sig, np.ndarray):
        if sig.shape != (read_len, n_sig):
            raise ValueError("Samples were not loaded correctly")
    else:
        if len(sig) != n_sig:
            raise ValueError("Samples were not loaded correctly")
        for ch in range(n_sig):
            if len(sig[ch]) != samps_per_frame[ch] * read_len:
                raise ValueError("Samples were not loaded correctly")


# ------------------- /Reading Signals -------------------#


def _digi_bounds(fmt):
    """Return min and max digital values for each format type.

    Parmeters
    ---------
    fmt : str, list
        The WFDB dat format, or a list of them.

    Returns
    -------
    tuple (int, int)
        The min and max WFDB digital value per format type.

    """
    if isinstance(fmt, list):
        return [_digi_bounds(f) for f in fmt]
    return SAMPLE_VALUE_RANGE[fmt]


def _digi_nan(fmt):
    """Return the WFDB digital value used to store NAN for the format type.

    Parmeters
    ---------
    fmt : str, list
        The WFDB dat format, or a list of them.

    Returns
    -------
    int
        The WFDB digital value per format type.

    """
    if isinstance(fmt, list):
        return [_digi_nan(f) for f in fmt]
    return INVALID_SAMPLE_VALUE[fmt]


def est_res(signals):
    """Estimate the resolution of each signal in a multi-channel signal in bits.

    Ignore missing samples when estimating the resolution, up to 32 bits.

    Parameters
    ----------
    signals : ndarray, list
        A 2d numpy array representing a uniform multichannel signal, or
        a list of 1d numpy arrays representing multiple channels of
        signals with different numbers of samples per frame.

    Returns
    -------
    res : list
        A list of estimated integer resolutions for each channel.

    """
    res_levels = np.power(2, np.arange(0, 33))
    # Expanded sample signals. List of numpy arrays
    if isinstance(signals, list):
        n_sig = len(signals)
    # Uniform numpy array
    else:
        if signals.ndim == 1:
            n_sig = 1
        else:
            n_sig = signals.shape[1]
    res = []

    for ch in range(n_sig):
        # Estimate the number of steps as the range divided by the
        # minimum increment.
        if isinstance(signals, list):
            sorted_sig = np.sort(np.unique(signals[ch]))
        else:
            if signals.ndim == 1:
                sorted_sig = np.sort(np.unique(signals))
            else:
                sorted_sig = np.sort(np.unique(signals[:, ch]))

        if np.isinf(sorted_sig).any():
            raise ValueError("Signal contains inf. Cannot perform adc.")
        # Missing physical samples have a dedicated digital marker and must
        # not affect the estimated resolution.
        sorted_sig = sorted_sig[~np.isnan(sorted_sig)]
        if len(sorted_sig) < 2:
            res.append(0)
            continue

        min_inc = min(np.diff(sorted_sig))

        if min_inc == 0:
            # Case where signal is flat. Resolution is 0.
            res.append(0)
        else:
            nlevels = 1 + (sorted_sig[-1] - sorted_sig[0]) / min_inc
            if nlevels >= res_levels[-1]:
                res.append(32)
            else:
                res.append(np.where(res_levels >= nlevels)[0][0])

    return res


def _wfdb_fmt(bit_res, single_fmt=True):
    """Return the most suitable WFDB format(s) to use given signal resolutions.

    Parameters
    ----------
    bit_res : int, list
        The resolution of the signal, or a list of resolutions, in bits.
    single_fmt : bool, optional
        Whether to return the format for the maximum resolution signal.

    Returns
    -------
    fmt : str, list
        The most suitable WFDB format(s) used to encode the signal(s).

    """
    if isinstance(bit_res, list):
        # Return a single format
        if single_fmt:
            bit_res = [max(bit_res)] * len(bit_res)

        return [_wfdb_fmt(r) for r in bit_res]

    if bit_res <= 8:
        return "80"
    elif bit_res <= 12:
        return "212"
    elif bit_res <= 16:
        return "16"
    elif bit_res <= 24:
        return "24"
    else:
        return "32"


def _fmt_res(fmt, max_res=False):
    """Return the resolution of the WFDB dat format(s).

    Uses the BIT_RES dictionary, but accepts lists and other options.

    Parameters
    ----------
    fmt : str
        The WFDB format. Can be a list of valid fmts. If it is a list,
        and `max_res` is True, the list may contain None.
    max_res : bool, optional
        If given a list of fmts, whether to return the highest
        resolution.

    Returns
    -------
    bit_res : int, list
        The resolution(s) of the dat format(s) in bits.

    """
    if isinstance(fmt, list):
        if max_res:
            # Allow None
            bit_res = np.max([_fmt_res(f) for f in fmt if f is not None])
        else:
            bit_res = [_fmt_res(f) for f in fmt]
        return bit_res

    return BIT_RES[fmt]


def _np_dtype(bit_res, discrete):
    """Return the minimum numpy dtype that can store a bit resolution.

    Parameters
    ----------
    bit_res : int
        The bit resolution.
    discrete : bool
        Whether the dtype is to be int or float.

    Returns
    -------
    dtype : str
        String numpy dtype used to store the signal of the given
        resolution.

    """
    bit_res = min(bit_res, 64)

    for np_res in [8, 16, 32, 64]:
        if bit_res <= np_res:
            break

    if discrete:
        return "int" + str(np_res)
    else:
        # No float8 dtype
        return "float" + str(max(np_res, 16))


def _check_dat_values(
    signal_snapshot,
    values,
    expanded,
    sig_len,
    *,
    n_sig=None,
    formats=None,
    samps_per_frame=None,
):
    """Check digital shapes and format bounds from explicit values."""
    if n_sig is None and signal_snapshot is not None:
        n_sig = signal_snapshot.n_channels
    if expanded:
        if signal_snapshot is None:
            # Direct Record calls have historically filled this list in place.
            spf = samps_per_frame
            for ch in range(len(spf)):
                if spf[ch] is None:
                    spf[ch] = 1
        else:
            spf = [channel.samps_per_frame or 1 for channel in signal_snapshot.channels]
        if n_sig != len(values):
            raise ValueError("n_sig does not match the length of e_d_signal")
        for ch in range(n_sig):
            if len(values[ch]) != spf[ch] * sig_len:
                raise ValueError(
                    f"Length of channel {ch} does not match "
                    f"samps_per_frame[{ch}]*sig_len"
                )
    elif (sig_len, n_sig) != values.shape:
        print("sig_len: ", sig_len)
        print("n_sig: ", n_sig)
        print("d_signal.shape: ", values.shape)
        raise ValueError("sig_len and n_sig do not match shape of d_signal")

    for ch in range(n_sig):
        fmt = (
            signal_snapshot.channels[ch].fmt
            if signal_snapshot is not None
            else formats[ch]
        )
        dmin, dmax = _digi_bounds(fmt)
        samples = values[ch] if expanded else values[:, ch]
        chmin = np.min(samples)
        chmax = np.max(samples)
        if chmin < dmin or chmax > dmax:
            raise IndexError(
                "Channel "
                + str(ch)
                + " contain values outside allowed range ["
                + str(dmin)
                + ", "
                + str(dmax)
                + "] for fmt "
                + str(fmt)
            )


def _write_dat_files(signal_snapshot, values, expanded, write_dir, wfdb_archive):
    """Write grouped dat files from explicit channel fields and digital arrays."""
    storage = signal_snapshot.storage
    file_names, dat_channels = describe_list_indices(
        [channel.file_name for channel in storage]
    )
    for file_name in file_names:
        channels = dat_channels[file_name]
        first = storage[channels[0]]
        offset = (
            first.byte_offset if "byte_offset" in signal_snapshot.present_fields else 0
        )
        if expanded:
            wr_dat_file(
                file_name,
                first.fmt,
                None,
                offset,
                True,
                [values[channel] for channel in channels],
                [storage[channel].samps_per_frame or 1 for channel in channels],
                write_dir=write_dir,
                wfdb_archive=wfdb_archive,
            )
        else:
            wr_dat_file(
                file_name,
                first.fmt,
                values[:, channels[0] : channels[-1] + 1],
                offset,
                write_dir=write_dir,
                wfdb_archive=wfdb_archive,
            )


def wr_dat_file(
    file_name,
    fmt,
    d_signal,
    byte_offset,
    expanded=False,
    e_d_signal=None,
    samps_per_frame=None,
    write_dir="",
    wfdb_archive=None,
):
    """Write a dat file. All bytes are written one at a time to avoid endianness issues.

    Parameters
    ----------
    file_name : str
        Name of the dat file.
    fmt : str
        WFDB fmt of the dat file.
    d_signal : ndarray
        The digital conversion of the signal, as a 2d numpy array.
    byte_offset : int
        The byte offset of the dat file.
    expanded : bool, optional
        Whether to transform the `e_d_signal` attribute (True) or
        the `d_signal` attribute (False).
    e_d_signal : ndarray, optional
        The expanded digital conversion of the signal, as a list of 1d
        numpy arrays.
    samps_per_frame : list, optional
        The samples/frame for each signal of the dat file.
    write_dir : str, optional
        The directory to write the output file to.
    wfdb_archive : WFDBArchive, optional
        An open .wfdb archive to write the dat file to, instead of
        `write_dir`.

    Returns
    -------
    N/A

    """
    file_path = os.path.join(write_dir, file_name)

    # Combine list of arrays into single array
    if expanded:
        n_sig = len(e_d_signal)
        if len(samps_per_frame) != n_sig:
            raise ValueError("mismatch between samps_per_frame and e_d_signal")

        sig_len = len(e_d_signal[0]) // samps_per_frame[0]
        for sig, spf in zip(e_d_signal, samps_per_frame):
            if len(sig) != sig_len * spf:
                raise ValueError("mismatch in lengths of expanded signals")

        # Effectively create MxN signal, with extra frame samples acting
        # like extra channels
        d_signal = np.zeros((sig_len, sum(samps_per_frame)), dtype="int64")
        # Counter for channel number
        expand_ch = 0
        for ch in range(n_sig):
            spf = samps_per_frame[ch]
            for framenum in range(spf):
                d_signal[:, expand_ch] = e_d_signal[ch][framenum::spf]
                expand_ch = expand_ch + 1
    else:
        # Non-expanded format always has 1 sample per frame
        n_sig = d_signal.shape[1]
        samps_per_frame = [1] * n_sig

    if fmt == "80":
        # Convert to 8 bit offset binary form, and to unsigned 8 bit dtype to
        # write (and flatten if necessary)
        b_write = (d_signal + 128).astype("uint8").reshape(-1)

    elif fmt == "212":
        # Format 212 packs two signed 12-bit samples into three bytes.
        # Reuse little-endian int16 input when it is already in frame order.
        samples = np.asarray(d_signal, dtype="<i2", order="C").reshape(-1)
        sample_bytes = samples.view("u1")
        n_bytes = _required_byte_num("write", fmt, samples.size)
        b_write = np.empty(n_bytes, dtype="uint8")

        # The low bytes go on either side of the shared high nibbles.
        b_write[0::3] = sample_bytes[0::4]
        b_write[2::3] = sample_bytes[2::4]

        # For an unpaired last sample the upper nibble stays zero.
        middle = b_write[1::3]
        np.bitwise_and(sample_bytes[1::4], 0x0F, out=middle)
        middle[: samples.size // 2] |= sample_bytes[3::4] << 4

    elif fmt == "16":
        # Little-endian 16 bit two's complement, written byte by byte
        b_write = d_signal.astype("<i2").reshape(-1).view("u1")

    elif fmt == "24":
        # Little-endian 32 bit two's complement (as int24 is not an option),
        # without the most significant byte of each sample
        b_write = d_signal.astype("<i4").reshape(-1, 1).view("u1")[:, :3].reshape(-1)

    elif fmt == "32":
        # Little-endian 32 bit two's complement, written byte by byte
        b_write = d_signal.astype("<i4").reshape(-1).view("u1")

    elif fmt in ("508", "516", "524"):
        import soundfile

        if any(spf != samps_per_frame[0] for spf in samps_per_frame):
            raise ValueError(
                "All channels in a FLAC signal file must have the same "
                "sampling rate and samples per frame"
            )
        if n_sig > 8:
            raise ValueError(
                "A single FLAC signal file cannot contain more than 8 channels"
            )

        d_signal = d_signal.reshape(-1, n_sig, samps_per_frame[0])
        d_signal = d_signal.transpose(0, 2, 1)
        d_signal = d_signal.reshape(-1, n_sig)

        if fmt == "508":
            d_signal = d_signal.astype("int16")
            np.left_shift(d_signal, 8, out=d_signal)
            subtype = "PCM_S8"
        elif fmt == "516":
            d_signal = d_signal.astype("int16")
            subtype = "PCM_16"
        elif fmt == "524":
            d_signal = d_signal.astype("int32")
            np.left_shift(d_signal, 8, out=d_signal)
            subtype = "PCM_24"
        else:
            raise ValueError(f"unknown format ({fmt})")

        target = io.BytesIO() if wfdb_archive is not None else file_path
        sf = soundfile.SoundFile(
            target,
            mode="w",
            samplerate=96000,
            channels=n_sig,
            subtype=subtype,
            format="FLAC",
        )
        with sf:
            sf.write(d_signal)
        if wfdb_archive is not None:
            wfdb_archive.write(file_name, target.getbuffer())
        return

    else:
        raise ValueError(
            "This library currently only supports writing the "
            "following formats: " + ", ".join(WRITABLE_FMTS)
        )

    # Byte offset in the file
    if byte_offset is not None and byte_offset > 0:
        print(
            "Writing file "
            + file_name
            + " with "
            + str(byte_offset)
            + " empty leading bytes"
        )
        b_write = np.append(np.zeros(byte_offset, dtype="uint8"), b_write)

    # Write the bytes to the file
    if wfdb_archive is not None:
        wfdb_archive.write(file_name, np.ascontiguousarray(b_write))
    else:
        with open(file_path, "wb") as f:
            b_write.tofile(f)


def describe_list_indices(full_list):
    """Describe the indices of the given list.

    Parameters
    ----------
    full_list : list
        The list of items to order.

    Returns
    -------
    unique_elements : list
        A list of the unique elements of the list, in the order in which
        they first appear.
    element_indices : dict
        A dictionary of lists for each unique element, giving all the
        indices in which they appear in the original list.

    """
    unique_elements = []
    element_indices = {}

    for i in range(len(full_list)):
        item = full_list[i]
        # new item
        if item not in unique_elements:
            unique_elements.append(item)
            element_indices[item] = [i]
        # previously seen item
        else:
            element_indices[item].append(i)
    return unique_elements, element_indices


def _dat_file_size(file_name, dir_name, pn_dir, wfdb_archive=None):
    """Return the size in bytes of a dat file.

    Parameters
    ----------
    file_name : str
        Name of the dat file.
    dir_name : str
        The full directory where the dat file is located, if local or cloud.
    pn_dir : str or None
        The PhysioNet directory where the dat file is located, if remote.
    wfdb_archive : WFDBArchive, optional
        An open .wfdb archive to read the dat file from.

    Returns
    -------
    file_size : int
        The size of the dat file in bytes.
    """
    # If the dat file is in a .wfdb archive, get its uncompressed size
    if wfdb_archive is not None:
        return wfdb_archive.file_size(file_name)

    # If this is a cloud path, use fsspec to open the file
    if any(dir_name.startswith(proto) for proto in READ_URI_PROTOCOLS):
        with _coreio._fsspec_open(
            _coreio._join_path(dir_name, file_name), mode="rb"
        ) as f:
            return f.seek(0, os.SEEK_END)

    # If the PhysioNet database path is provided, get the remote size
    if pn_dir is not None:
        # check to make sure a cloud path isn't being passed under pn_dir
        if any(pn_dir.startswith(proto) for proto in READ_URI_PROTOCOLS):
            raise ValueError(
                "Cloud paths should be passed under record_name, not under pn_dir"
            )

        return download._remote_file_size(file_name=file_name, pn_dir=pn_dir)

    # If it isn't a cloud path or a PhysioNet path, we treat as a local file
    return os.path.getsize(os.path.join(dir_name, file_name))


def _infer_sig_len(
    file_name,
    fmt,
    tsamps_per_frame,
    byte_offset,
    dir_name,
    pn_dir=None,
    wfdb_archive=None,
):
    """Infer the length of a signal from a dat file.

    Parameters
    ----------
    file_name : str
        Name of the dat file.
    fmt : str
        WFDB fmt of the dat file.
    tsamps_per_frame : int
        Total number of samples per frame contained in the dat file.
    byte_offset : int or None
        The byte offset of the dat file.  None is equivalent to zero.
    dir_name : str
        The full directory where the dat file(s) are located, if the dat
        file(s) are local or on the cloud.
    pn_dir : str, optional
        The PhysioNet directory where the dat file(s) are located, if
        the dat file(s) are on a PhysioNet server.
    wfdb_archive : WFDBArchive, optional
        An open .wfdb archive to read the dat file from instead of
        `dir_name` or `pn_dir`.

    Returns
    -------
    sig_len : int
        The length of the signal file in frames.

    Notes
    -----
    sig_len * tsamps_per_frame * bytes_per_sample == file_size

    """
    file_size = _dat_file_size(file_name, dir_name, pn_dir, wfdb_archive)

    if byte_offset is None:
        byte_offset = 0
    data_size = file_size - byte_offset
    sig_len = int(data_size / (BYTES_PER_SAMPLE[fmt] * tsamps_per_frame))

    return sig_len


def _format8_missing_skew_tails(
    file_names,
    formats,
    samples_per_frame,
    byte_offsets,
    skews,
    channels,
    start,
    stop,
    dir_name,
    pn_dir=None,
    wfdb_archive=None,
):
    """Count absent aligned format-8 frames for selected channels."""
    available = {}
    for channel in channels:
        if formats[channel] != "8" or not skews[channel]:
            continue
        file_name = file_names[channel]
        if file_name not in available:
            total_samples = sum(
                spf or 1
                for name, spf in zip(file_names, samples_per_frame)
                if name == file_name
            )
            available[file_name] = _infer_sig_len(
                file_name,
                "8",
                total_samples,
                byte_offsets[channel],
                dir_name,
                pn_dir,
                wfdb_archive,
            )
    return [
        min(stop - start, max(0, stop + (skews[ch] or 0) - available[file_names[ch]]))
        if formats[ch] == "8" and skews[ch]
        else 0
        for ch in channels
    ]
