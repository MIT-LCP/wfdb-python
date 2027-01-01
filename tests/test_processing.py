import math
import tracemalloc
from unittest import mock

import numpy as np
import pytest

import wfdb
from wfdb import processing


class TestProcessing:
    """Test processing functions"""

    def test_resample_ann_exact_boundaries(self):
        # At 700 Hz, sample 700 is exactly one second into the recording.
        samples = np.array([0, 699, 700, 701, 1400], dtype=np.int16)
        actual = processing.resample_ann(samples, 700, 360)
        np.testing.assert_array_equal(actual, [0, 359, 360, 361, 720])
        assert actual.dtype == np.int64

    def test_resample_ann_rounds_half_up(self):
        # Sample 18 maps to 12.5, so rounding to even would choose 12.
        samples = np.array([17, 18, 19])
        actual = processing.resample_ann(samples, 360, 250)
        np.testing.assert_array_equal(actual, [12, 13, 13])

    @pytest.mark.parametrize("length, expected", [(3601, 1799), (3602, 1800)])
    def test_resample_ann_output_length(self, length, expected):
        # The same midpoint is past the last output sample only in the shorter record.
        y, _ = processing.resample_sig(np.zeros(length), 500, 250)
        samples = np.array([1, 3599], dtype=np.int16)
        np.testing.assert_array_equal(
            processing.resample_ann(samples, 500, 250), [1, 1800]
        )
        actual = processing.resample_ann(samples, 500, 250, output_length=len(y))
        np.testing.assert_array_equal(actual, [1, expected])
        assert actual.dtype == np.int64

    @pytest.mark.parametrize(
        "length, error", [(0, ValueError), (1.5, TypeError), (True, TypeError)]
    )
    def test_resample_ann_invalid_output_length(self, length, error):
        with pytest.raises(error, match="output_length"):
            processing.resample_ann([0], 500, 250, output_length=length)

    @pytest.mark.parametrize(
        "resample, channels",
        [(processing.resample_singlechan, 1), (processing.resample_multichan, 2)],
    )
    @pytest.mark.parametrize(
        "length, output_length, expected",
        [
            (701, 360, [0, 180, 359, 359]),
            (702, 361, [0, 180, 359, 360]),
        ],
    )
    def test_resample_paired_endpoint(
        self, resample, channels, length, output_length, expected
    ):
        # Sample 700 is exactly one second in. Only the longer output has index 360.
        x = np.arange(length, dtype=float)
        if channels == 2:
            x = np.column_stack((x, -x))
        ann = wfdb.Annotation(
            "test",
            "atr",
            sample=np.array([0, 350, 699, 700]),
            symbol=["N", "N", "N", "V"],
        )
        y, result = resample(x, ann, fs=700, fs_target=360)

        assert y.shape == (output_length, *x.shape[1:])
        np.testing.assert_array_equal(result.sample, expected)
        assert result.symbol == ["N", "N", "N", "V"]
        assert result.fs == 360
        np.testing.assert_array_equal(ann.sample, [0, 350, 699, 700])

    @pytest.mark.parametrize(
        "resample, channels",
        [(processing.resample_singlechan, 1), (processing.resample_multichan, 2)],
    )
    @pytest.mark.parametrize("field", ["label_store", "description", "symbol"])
    def test_resample_paired_labels(self, tmp_path, resample, channels, field):
        # A reader may request just one label field. Even a familiar symbol
        # can have a record-specific definition that must survive a write.
        source = tmp_path / "source.atr"
        wfdb.Annotation(
            "source",
            "atr",
            sample=np.array([100, 500, 900]),
            label_store=np.array([1, 5, 1]),
            custom_labels=[(5, "V", "Study group V")],
            fs=500,
        ).write(source)
        ann = wfdb.read_annotations(source, label_fields=field, summarize_labels=True)
        x = np.zeros(1000) if channels == 1 else np.zeros((1000, 2))

        _, result = resample(x, ann, fs=500, fs_target=250)

        assert result.get_label_fields() == [field]
        np.testing.assert_array_equal(getattr(result, field), getattr(ann, field))
        output = tmp_path / "output.atr"
        result.write(output)
        reread = wfdb.read_annotations(
            output, label_fields=["label_store", "description"]
        )
        np.testing.assert_array_equal(reread.sample, [50, 250, 450])
        np.testing.assert_array_equal(reread.label_store, [1, 5, 1])
        assert reread.description[1] == "Study group V"
        assert ann.contained_labels.equals(result.contained_labels)

    @pytest.mark.parametrize(
        "resample, channels",
        [(processing.resample_singlechan, 1), (processing.resample_multichan, 2)],
    )
    def test_resample_paired_rounds_to_nearest_sample(self, resample, channels):
        # 340 * 360 / 701 is 174.6: the annotation belongs on output sample 175,
        # where the impulse peak lands, not on 174 where truncating puts it. The
        # int16 annotation also catches a multiply that overflows before scaling.
        x = np.zeros(701)
        x[340] = 1.0
        if channels == 2:
            x = np.column_stack((x, np.zeros(701)))
        ann = wfdb.Annotation("test", "atr", sample=np.array([340], dtype=np.int16))
        resampled_x, result = resample(x, ann, fs=700, fs_target=360)

        peak = resampled_x[:, 0] if channels == 2 else resampled_x
        assert np.argmax(peak) == 175
        np.testing.assert_array_equal(result.sample, [175])

    def test_resample_paired_matches_signal_peak_for_every_sample(self):
        # Regression for the truncated mapping: an impulse at any input sample
        # resamples onto the output sample its annotation lands on.
        for sample in range(701):
            x = np.zeros(701)
            x[sample] = 1.0
            ann = wfdb.Annotation("test", "atr", sample=np.array([sample]))
            resampled_x, result = processing.resample_singlechan(
                x, ann, fs=700, fs_target=360
            )
            assert result.sample[0] == np.argmax(resampled_x), sample

    def test_resample_paired_trailing_samples(self):
        # Several annotations can fall in the same truncated output interval.
        ann = wfdb.Annotation("test", "atr", sample=np.array([0, 19, 20, 21, 22]))
        y, result = processing.resample_singlechan(np.zeros(23), ann, 1000, 100)
        assert len(y) == 2
        np.testing.assert_array_equal(result.sample, [0, 1, 1, 1, 1])

    @pytest.mark.parametrize("sample", [-1, 701])
    def test_resample_paired_invalid_input(self, sample):
        ann = wfdb.Annotation("test", "atr", sample=np.array([sample]))
        with pytest.raises(ValueError, match="input signal"):
            processing.resample_singlechan(np.zeros(701), ann, 700, 360)

    @pytest.mark.parametrize(
        "fs, fs_target", [(360, np.int16(250)), (np.float16(360), 250)]
    )
    def test_resample_numpy_rates(self, fs, fs_target):
        # The intermediate product (360 * 250) exceeds both int16 and float16.
        x = np.zeros(360)
        x[180] = 1
        ann = wfdb.Annotation("test", "atr", sample=np.array([180]))

        y, result = processing.resample_singlechan(x, ann, fs, fs_target)

        assert len(y) == 250
        assert np.argmax(y) == 125
        np.testing.assert_array_equal(result.sample, [125])

    @pytest.mark.parametrize("value", [2.5, np.nan])
    def test_resample_one_sample(self, value):
        """One input sample defines a constant signal on the output grid."""
        y, t = processing.resample_sig(np.array([value]), fs=100, fs_target=400)

        np.testing.assert_allclose(y, [value] * 4)
        np.testing.assert_array_equal(t, [0.0, 0.25, 0.5, 0.75])

    def test_resample_one_frame_with_annotations(self):
        """An annotation on the only frame stays at the start of both channels."""
        x = np.array([[1.0, -2.0]])
        ann = wfdb.Annotation("test", "atr", sample_indices=np.array([0]))

        y, result = processing.resample_multichan(x, ann, fs=100, fs_target=250)

        np.testing.assert_allclose(y, [[1.0, -2.0], [1.0, -2.0]])
        np.testing.assert_array_equal(result.sample_indices, [0])
        assert result.fs == 250

    def test_resample_no_output_samples(self):
        ann = wfdb.Annotation("test", "atr", sample=np.array([0]))
        with pytest.raises(ValueError, match="no samples"):
            processing.resample_singlechan(np.zeros(2), ann, 1000, 100)

    def test_resample_single(self):
        sig, fields = wfdb.rdsamp("sample-data/100")
        ann = wfdb.rdann("sample-data/100", "atr")

        fs = fields["fs"]
        fs_target = 50

        new_sig, new_ann = processing.resample_singlechan(sig[:, 0], ann, fs, fs_target)

        expected_length = int(sig.shape[0] * fs_target / fs)

        assert new_sig.shape[0] == expected_length

    def test_resample_multi(self):
        sig, fields = wfdb.rdsamp("sample-data/100")
        ann = wfdb.rdann("sample-data/100", "atr")

        fs = fields["fs"]
        fs_target = 50

        new_sig, new_ann = processing.resample_multichan(sig, ann, fs, fs_target)

        expected_length = int(sig.shape[0] * fs_target / fs)

        assert new_sig.shape[0] == expected_length
        assert new_sig.shape[1] == sig.shape[1]

    def test_resample_leading_nan(self):
        """Leading NaN values are filled before resampling, then marked as NaN."""
        x = np.array([np.nan, np.nan, 1.0, 2.0, 3.0, 4.0])
        filled = np.array([1.0, 1.0, 1.0, 2.0, 3.0, 4.0])

        new_x, _ = processing.resample_sig(x, fs=2, fs_target=4)
        expected, _ = processing.resample_sig(filled, fs=2, fs_target=4)

        # Output positions 0 to 1.5 are next to a NaN input sample
        expected[:4] = np.nan
        np.testing.assert_allclose(new_x, expected)

    def test_resample_trailing_and_inner_nan(self):
        """Inner and trailing NaN values are filled, then marked as NaN."""
        x = np.array([1.0, np.nan, 3.0, 4.0, np.nan, np.nan])
        filled = np.array([1.0, 2.0, 3.0, 4.0, 4.0, 4.0])

        new_x, _ = processing.resample_sig(x, fs=2, fs_target=4)
        expected, _ = processing.resample_sig(filled, fs=2, fs_target=4)

        # Positions 0.5 to 1.5 and 3.5 onwards are next to a NaN input sample
        expected[[1, 2, 3]] = np.nan
        expected[7:] = np.nan
        np.testing.assert_allclose(new_x, expected)

    def test_resample_marks_nan(self):
        """Output samples at or next to NaN input samples are NaN."""
        x = np.arange(12.0)
        x[6] = np.nan

        new_x, new_t = processing.resample_sig(x, fs=4, fs_target=8)

        assert np.isnan(new_x).tolist() == ((new_t > 5) & (new_t < 7)).tolist()

    def test_resample_missing_next_to_aligned_sample(self):
        # Output 90 of 100 is exactly input 63 of 70, even though
        # (70 / 100) * 90 evaluates to 62.99999999999999.
        x = np.ones(70)
        x[62] = np.nan

        y, _ = processing.resample_sig(x, fs=250, fs_target=360)

        assert np.flatnonzero(np.isnan(y)).tolist() == [88, 89]

    @pytest.mark.parametrize("fs_target", [7, 18, 23])
    def test_resample_gap_boundaries(self, fs_target):
        # Two gaps separated by a single good sample may touch on the
        # output grid. Keep the good sample if the grid hits it exactly.
        x = np.ones(12)
        gaps = np.array([0, 1, 3, 5, 6, 11])
        x[gaps] = np.nan
        y, _ = processing.resample_sig(x, fs=12, fs_target=fs_target)

        # Compare distances in integer units of 1 / fs_target input samples.
        positions = np.arange(fs_target) * len(x)
        expected = np.any(
            abs(positions[:, None] - gaps * fs_target) < fs_target, axis=1
        )
        np.testing.assert_array_equal(np.isnan(y), expected)
        np.testing.assert_allclose(y[~expected], 1)

    def test_resample_sparse_gap_memory(self):
        x = np.ones(100_000)
        x[50_000] = np.nan
        tracemalloc.start()
        try:
            y, _ = processing.resample_sig(x, fs=100, fs_target=400)
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()

        np.testing.assert_array_equal(
            np.flatnonzero(np.isnan(y)), np.arange(199_997, 200_004)
        )
        # Building integer arrays for every output sample used over 22 MiB.
        assert peak < 16 * 2**20

    @pytest.mark.parametrize(
        "gap, expected", [([500], [50]), (list(range(501, 509)), [50, 51])]
    )
    def test_resample_marks_nan_downsampling(self, gap, expected):
        """Gaps between two output samples are still marked when downsampling."""
        x = np.sin(np.arange(1000) / 50)
        x[gap] = np.nan

        new_x, _ = processing.resample_sig(x, fs=1000, fs_target=100)

        assert np.flatnonzero(np.isnan(new_x)).tolist() == expected

    @pytest.mark.parametrize(
        "length, fs, fs_target, gap, expected",
        [
            (1001, 1000, 100, 5, 0),  # nearer 0 than 10.01
            (23, 1000, 100, 6, 1),  # nearer 11.5 than 0
            (1000, 1000, 100, 505, 51),  # halfway between 500 and 510
            (12, 360, 180, 5, 3),  # halfway between 4 and 6
            (1000, 1000, 100, 999, 99),  # after the last output sample
        ],
    )
    def test_resample_missing_on_output_grid(
        self, length, fs, fs_target, gap, expected
    ):
        """A missing sample follows the nearest output, including at a midpoint."""
        x = np.ones(length)
        x[gap] = np.nan

        y, _ = processing.resample_sig(x, fs, fs_target)

        assert np.flatnonzero(np.isnan(y)).tolist() == [expected]
        np.testing.assert_allclose(y[~np.isnan(y)], 1)

    def test_normalize_bound(self):
        sig, _ = wfdb.rdsamp("sample-data/100")
        lb = -5
        ub = 15

        x = processing.normalize_bound(sig[:, 0], lb, ub)
        assert x.shape[0] == sig.shape[0]
        assert np.min(x) >= lb
        assert np.max(x) <= ub

    def test_find_peaks(self):
        x = [0, 2, 1, 0, -10, -15, -15, -15, 9, 8, 0, 0, 1, 2, 10]
        hp, sp = processing.find_peaks(x)
        assert np.array_equal(hp, [1, 8])
        assert np.array_equal(sp, [6, 10])

    def test_find_peaks_flat_sections(self):
        # A flat top and a flat bottom are peaks. Flat steps on the way up or
        # down, and a flat end, are not.
        x = [0, 1, 1, 2, 5, 5, 5, 5, 3, 3, 1, 1, 1, 4, 4]
        hp, sp = processing.find_peaks(x)
        assert hp.size == 0
        np.testing.assert_array_equal(sp, [5, 11])

    def test_find_peaks_infinite_plateaus(self):
        # Use the lower middle index for the even top and the center of the bottom.
        x = np.array([0, np.inf, np.inf, 0, -np.inf, -np.inf, -np.inf, 0])
        with np.errstate(invalid="raise"):
            hp, sp = processing.find_peaks(x)
        assert hp.size == 0
        np.testing.assert_array_equal(sp, [1, 5])

    @pytest.mark.parametrize("level", [1, np.inf, -np.inf])
    @pytest.mark.parametrize("dtype", [float, object])
    def test_find_peaks_gap_in_flat_section(self, level, dtype):
        x = np.array([0, level, level, np.nan, level, level, 0], dtype=dtype)
        hp, sp = processing.find_peaks(x)
        assert hp.size == 0
        assert sp.size == 0

    def test_find_peaks_on_either_side_of_gap(self):
        # Pairing the two flat sections across the gap would give a false
        # minimum at index 7, even though that sample itself is present.
        x = np.array([0, 2, 2, 0, -1, -1, -1, -1, np.nan, -2, -2, 0, 1, 0])
        hp, sp = processing.find_peaks(x)
        np.testing.assert_array_equal(hp, [12])
        np.testing.assert_array_equal(sp, [1])

    @pytest.mark.parametrize("dtype", [np.int8, np.int16, np.int32, np.int64])
    def test_find_peaks_signed_integer_limits(self, dtype):
        limits = np.iinfo(dtype)
        x = np.array([0, limits.max, limits.min, 0], dtype=dtype)
        hp, sp = processing.find_peaks(x)
        np.testing.assert_array_equal(hp, [1, 2])
        assert sp.size == 0

    @pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.uint32, np.uint64])
    def test_find_peaks_unsigned_integer_limits(self, dtype):
        limits = np.iinfo(dtype)
        x = np.array([0, limits.max, 0, 0, limits.max, limits.max, 0], dtype=dtype)
        hp, sp = processing.find_peaks(x)
        np.testing.assert_array_equal(hp, [1])
        np.testing.assert_array_equal(sp, [2, 4])

    def test_find_peaks_uint64_small_differences(self):
        # These distinct samples become equal if first converted to float64.
        base = 2**63
        x = np.array([base, base + 1, base, base + 1], dtype=np.uint64)
        hp, sp = processing.find_peaks(x)
        np.testing.assert_array_equal(hp, [1, 2])
        assert sp.size == 0

    def test_find_peaks_digital_record(self, tmp_path):
        x = np.array([0, 32767, -32767, 0], dtype=np.int16)
        wfdb.wrsamp(
            "peaks",
            fs=250,
            units=["mV"],
            sig_name=["ECG"],
            d_signal=x[:, None],
            fmt=["16"],
            adc_gain=[200],
            baseline=[0],
            write_dir=tmp_path,
        )
        record = wfdb.rdrecord(str(tmp_path / "peaks"), physical=False, return_res=16)
        hp, sp = processing.find_peaks(record.d_signal[:, 0])
        np.testing.assert_array_equal(hp, [1, 2])
        assert sp.size == 0

    def test_find_peaks_empty(self):
        x = []
        hp, sp = processing.find_peaks(x)
        assert hp.shape == (0,)
        assert sp.shape == (0,)

    def test_find_local_peaks(self):
        # the sample `radius` positions to the right is part of the window
        x = np.array([0, 1, 2, 3, 2, 1, 0], dtype=float)
        assert np.array_equal(processing.find_local_peaks(x, 1), [3])
        x = np.array([0, 1, 3, 2, 10, 5, 1, 0], dtype=float)
        assert np.array_equal(processing.find_local_peaks(x, 2), [4])

    def test_find_local_peaks_list(self):
        """A list works as well as an array."""
        assert processing.find_local_peaks([0, 1, 2, 3, 2, 1, 0], 1).tolist() == [3]

    @pytest.mark.parametrize("signal", [[], np.empty(0)])
    def test_find_local_peaks_empty(self, signal):
        peaks = processing.find_local_peaks(signal=signal, radius=1)
        assert peaks.shape == (0,)

    @staticmethod
    def _scan_peaks(sig, radius):
        """Find local peaks one sample at a time, as find_local_peaks used to."""
        peak_inds = []
        i = 0
        while i < len(sig):
            if sig[i] == sig[max(0, i - radius) : i + radius + 1].max():
                peak_inds.append(i)
                i += radius
            else:
                i += 1
        return peak_inds

    @pytest.mark.parametrize("block_size", [65536, 1, 7])
    @pytest.mark.parametrize("radius", [1, 3, 10, 200])
    @pytest.mark.parametrize("n", [2, 5, 50, 1000, 20000])
    def test_find_local_peaks_matches_scan(self, monkeypatch, n, radius, block_size):
        """Give the same peaks as a sample-by-sample scan of the signal."""
        # Small blocks check peaks and flat tops that cross a block edge
        monkeypatch.setattr(processing.peaks, "_PEAK_BLOCK_SIZE", block_size)
        rng = np.random.default_rng(n * 1000 + radius)
        # Few distinct values, to give ties and flat tops
        ties = rng.integers(0, 4, n).astype(float)
        with_nan = rng.normal(size=n)
        with_nan[rng.random(n) < 0.05] = np.nan
        with_inf = rng.choice([0.0, 1.0, np.inf, -np.inf, np.nan], n)
        integers = rng.integers(-100, 100, n)
        for sig in (ties, with_nan, with_inf, integers):
            if np.min(sig) == np.max(sig):
                continue
            expected = self._scan_peaks(sig, radius)
            assert processing.find_local_peaks(sig, radius).tolist() == expected

    @pytest.mark.parametrize(
        "dtype",
        ["bool", "uint8", "int16", "uint64", "float16", "float32", "longdouble"]
        + ["complex64", "complex128", "object"],
    )
    def test_find_local_peaks_dtypes(self, dtype):
        """Work for any type of signal that can be compared."""
        sig = np.array([0, 2, 0, 3, 0, 0, 1, 1, 0], dtype=dtype)
        expected = self._scan_peaks(sig, 1)
        assert expected == [1, 3, 6, 7]
        assert processing.find_local_peaks(sig, 1).tolist() == expected

    def test_find_local_peaks_flat(self):
        """A long flat signal is fast and uses little memory."""
        sig = np.zeros(2_000_001)
        sig[-1] = 1
        tracemalloc.start()
        try:
            peaks = processing.find_local_peaks(sig, 50)
            peak_memory = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        assert peaks.tolist() == self._scan_peaks(sig, 50)
        # Checking every sample at once used about 110 MB
        assert peak_memory < 10 * 2**20

    def test_find_local_peaks_ecg(self):
        """Peaks on an ECG signal are window maxima at least `radius` apart."""
        record = wfdb.rdrecord("sample-data/100", sampto=36000, channels=[0])
        sig = record.p_signal[:, 0]
        peaks = processing.find_local_peaks(sig, 50)
        for i in peaks:
            assert sig[i] == sig[max(0, i - 50) : i + 51].max()
        assert np.all(np.diff(peaks) >= 50)

    def test_gqrs(self):
        record = wfdb.rdrecord(
            "sample-data/100",
            channels=[0],
            sampfrom=9998,
            sampto=19998,
            physical=False,
        )

        expected_peaks = [
            271,
            580,
            884,
            1181,
            1469,
            1770,
            2055,
            2339,
            2634,
            2939,
            3255,
            3551,
            3831,
            4120,
            4412,
            4700,
            5000,
            5299,
            5596,
            5889,
            6172,
            6454,
            6744,
            7047,
            7347,
            7646,
            7936,
            8216,
            8503,
            8785,
            9070,
            9377,
            9682,
        ]

        peaks = processing.gqrs_detect(
            d_sig=record.d_signal[:, 0],
            fs=record.fs,
            adc_gain=record.adc_gain[0],
            adc_zero=record.adc_zero[0],
            threshold=1.0,
        )

        assert np.array_equal(peaks, expected_peaks)

    def test_gqrs_matches_wfdb_gqrs_without_configuration_file(self):
        """
        ``sample-data/100.qrs`` was written by ``gqrs -r 100``, which uses
        WFDB's built-in parameters rather than those of ``gqrs.conf``. With
        those four values, ``gqrs_detect`` gives the same beats. With its own
        defaults, it misses the beat at sample 64.
        """
        record = wfdb.read_record(
            "sample-data/100", kind="digital", layout="uniform", channels=[0]
        )
        signal = wfdb.read_header("sample-data/100").signals[0]
        reference = wfdb.read_annotations("sample-data/100.qrs")
        expected = reference.sample[np.array(reference.symbol) == "N"]
        kwargs = dict(
            digital_signal=record.signals.values[:, 0],
            fs=record.metadata.fs,
            adc_gain=signal.adc_gain,
            adc_zero=signal.adc_zero,
        )

        peaks = processing.gqrs_detect(
            **kwargs, RRmin=0.2, RTmin=0.21, RTmax=0.35, QRSamin=150
        )

        assert len(expected) == 2273
        np.testing.assert_array_equal(peaks, expected)
        assert 64 not in processing.gqrs_detect(**kwargs)

    @staticmethod
    def _run_gqrs(x, fs, adc_gain, adc_zero):
        """Run GQRS, and return its annotations and final state."""
        conf = processing.qrs.GQRS.Conf(fs=fs, adc_gain=adc_gain)
        gqrs = processing.qrs.GQRS()
        annotations = gqrs.detect(x=x, conf=conf, adc_zero=adc_zero)
        return (
            [(a.time, a.type, a.subtype, a.num) for a in annotations],
            vars(conf),
            gqrs.smv.tolist(),
            gqrs.qfv.tolist(),
            int(gqrs.v1),
            gqrs.SIG_SMOOTH,
            gqrs.SIG_QRS,
        )

    @pytest.mark.parametrize(
        ("record_name", "channel", "fs", "sampto", "chunk_size"),
        [
            ("100", 0, None, 100000, None),
            ("100", 1, None, 100000, None),
            ("12726", 0, None, 100000, None),
            ("100", 0, 60, 100000, None),
            # Chunks that end at many different points in the signal
            ("100", 0, None, 100000, 1000),
            ("100", 0, None, 5000, 7),
            ("100", 0, None, 5000, 1),
        ],
    )
    def test_gqrs_filters_computed_ahead(
        self, monkeypatch, record_name, channel, fs, sampto, chunk_size
    ):
        """Computing the filters ahead gives the same result as qf() and sm()."""
        if chunk_size is not None:
            monkeypatch.setattr(processing.qrs.GQRS, "_AHEAD_CHUNK_SIZE", chunk_size)
        record = wfdb.rdrecord(
            f"sample-data/{record_name}",
            channels=[channel],
            sampto=sampto,
            physical=False,
        )
        x = record.d_signal[:, 0]
        if fs is not None:
            # A low sampling frequency, where the filters are shortest
            x = x[:: round(record.fs / fs)]
        else:
            fs = record.fs
        args = (x, fs, record.adc_gain[0], record.adc_zero[0])
        computed = []
        compute = processing.qrs.GQRS._compute_ahead

        def record_computed(self):
            result = compute(self)
            computed.append(result)
            return result

        with monkeypatch.context() as m:
            m.setattr(processing.qrs.GQRS, "_compute_ahead", record_computed)
            ahead = self._run_gqrs(*args)
        # The filters were computed ahead, once the running sums started
        assert any(isinstance(result, dict) for result in computed)

        with monkeypatch.context() as m:
            m.setattr(processing.qrs.GQRS, "_compute_ahead", lambda self: False)
            expected = self._run_gqrs(*args)
        assert ahead == expected
        assert len(ahead[0]) > 10

        # Stop using the filters computed ahead partway through
        use = processing.qrs.GQRS._qf_ahead

        def stop_early(self):
            if self._ahead and self._ahead["used"] == 5000:
                self._finish_ahead(self._ahead)
                self._ahead = False
            return use(self)

        monkeypatch.setattr(processing.qrs.GQRS, "_qf_ahead", stop_early)
        assert self._run_gqrs(*args) == expected

    def test_gqrs_filters_computed_ahead_memory(self, monkeypatch):
        """The filters for a long signal are computed in chunks of bounded size."""
        peaks = []
        compute = processing.qrs.GQRS._compute_ahead

        def measure(self):
            tracemalloc.start()
            try:
                result = compute(self)
                peaks.append(tracemalloc.get_traced_memory()[1])
            finally:
                tracemalloc.stop()
            return result

        monkeypatch.setattr(processing.qrs.GQRS, "_compute_ahead", measure)
        x = np.zeros(1_000_000, dtype=np.int16)
        processing.gqrs_detect(d_sig=x, fs=360, adc_gain=200, adc_zero=0)

        # Computing the whole signal at once used about 85 bytes per sample
        chunk_size = processing.qrs.GQRS._AHEAD_CHUNK_SIZE
        assert len(peaks) > len(x) // chunk_size
        assert max(peaks) < 8 * 2**20

    def test_correct_peaks(self):
        sig, fields = wfdb.rdsamp("sample-data/100")
        ann = wfdb.rdann("sample-data/100", "atr")
        fs = fields["fs"]
        min_bpm = 10
        max_bpm = 350
        min_gap = fs * 60 / min_bpm
        max_gap = fs * 60 / max_bpm

        y_idxs = processing.correct_peaks(
            sig=sig[:, 0],
            peak_inds=ann.sample,
            search_radius=int(max_gap),
            smooth_window_size=150,
        )

        yz = np.zeros(sig.shape[0])
        yz[y_idxs] = 1
        yz = np.where(yz[:10000] == 1)[0]

        expected_peaks = [
            77,
            370,
            663,
            947,
            1231,
            1515,
            1809,
            2045,
            2403,
            2706,
            2998,
            3283,
            3560,
            3863,
            4171,
            4466,
            4765,
            5061,
            5347,
            5634,
            5919,
            6215,
            6527,
            6824,
            7106,
            7393,
            7670,
            7953,
            8246,
            8539,
            8837,
            9142,
            9432,
            9710,
            9998,
        ]

        assert np.array_equal(yz, expected_peaks)

    def test_correct_peaks_window_edges(self):
        """Peaks at the edge of the search radius or the signal are found."""
        sig = np.zeros(30)
        sig[13] = 5
        sig[29] = 5

        # Peak exactly search_radius samples after the guess
        assert processing.correct_peaks(
            sig, np.array([10]), search_radius=3, smooth_window_size=9, peak_dir="up"
        ).tolist() == [13]
        # Peak on the last sample of the signal
        assert processing.correct_peaks(
            sig, np.array([27]), search_radius=5, smooth_window_size=9, peak_dir="up"
        ).tolist() == [29]

    @pytest.mark.parametrize("peak", [0, 1, 4, 6])
    @pytest.mark.parametrize("peak_dir", ["up", "down"])
    def test_correct_peaks_near_start(self, peak, peak_dir):
        """Peaks closer to the start than search_radius aren't shifted below 0."""
        sig = np.zeros(30)
        sig[peak] = 5 if peak_dir == "up" else -5

        assert processing.correct_peaks(
            sig, np.array([2]), search_radius=5, smooth_window_size=9, peak_dir=peak_dir
        ).tolist() == [peak]

    @pytest.mark.parametrize("peak_dir", ["up", "down", "both", "compare"])
    @pytest.mark.parametrize("guesses", [[20, 2], [20, 2, 20], [2, 20, 2], [2, 20]])
    def test_correct_peaks_preserves_input_order(self, peak_dir, guesses):
        """Unsorted guesses are corrected independently, including near zero."""
        sig = np.zeros(30)
        sig[[0, 20]] = -5 if peak_dir == "down" else 5
        result = processing.correct_peaks(
            sig,
            np.array(guesses),
            search_radius=5,
            smooth_window_size=9,
            peak_dir=peak_dir,
        )
        expected = [0 if guess == 2 else 20 for guess in guesses]
        np.testing.assert_array_equal(result, expected)

    def test_correct_peaks_unsorted_digital_record(self, tmp_path):
        digital = np.zeros((30, 1), dtype=np.int16)
        digital[[0, 20], 0] = 500
        wfdb.wrsamp(
            "unsorted_peaks",
            fs=250,
            units=["mV"],
            sig_name=["ECG"],
            d_signal=digital,
            fmt=["16"],
            adc_gain=[200],
            baseline=[0],
            write_dir=str(tmp_path),
        )
        record = wfdb.rdrecord(
            str(tmp_path / "unsorted_peaks"), physical=False, return_res=16
        )
        guesses = np.array([20, 2])
        result = processing.correct_peaks(
            record.d_signal[:, 0],
            guesses,
            search_radius=5,
            smooth_window_size=9,
            peak_dir="up",
        )
        np.testing.assert_array_equal(result, [20, 0])
        np.testing.assert_array_equal(guesses, [20, 2])


class TestComputeHr:
    """Tests for compute_hr."""

    def test_uses_last_rr_interval(self):
        """The rate after the last beat comes from the last RR interval."""
        hr = processing.compute_hr(sig_len=14, qrs_inds=[0, 2, 6, 12], fs=60)

        expected = np.full(14, np.nan)
        expected[3:7] = 60 * 60 / 2
        expected[7:13] = 60 * 60 / 4
        expected[13:] = 60 * 60 / 6
        np.testing.assert_allclose(hr, expected)

    def test_two_beats(self):
        """Two beats give one RR interval, so the rate is known after them."""
        hr = processing.compute_hr(sig_len=10, qrs_inds=[2, 6], fs=1)

        expected = np.full(10, np.nan)
        expected[7:] = 60 / 4
        np.testing.assert_allclose(hr, expected)

    @pytest.mark.parametrize("dtype", [np.int8, np.uint8, np.int16, np.uint16])
    def test_last_beat_at_dtype_limit(self, dtype):
        """The sample after the last beat must not wrap to the start."""
        last = np.iinfo(dtype).max
        beats = np.array([last - 75, last - 25, last], dtype=dtype)
        hr = processing.compute_hr(n_samples=last + 3, qrs_indices=beats, fs=50)

        expected = np.full(last + 3, np.nan)
        expected[last - 24 : last + 1] = 60
        expected[last + 1 :] = 120
        np.testing.assert_allclose(hr, expected)

    def test_rate_precision_with_float16_fs(self):
        """Converting slice bounds must not reduce the precision of the RR interval."""
        beats = np.array([0, 200], dtype=np.int32)
        hr = processing.compute_hr(n_samples=202, qrs_indices=beats, fs=np.float16(256))

        np.testing.assert_allclose(hr[201], 60 * 256 / 200)

    def test_last_beat_past_end(self):
        """A last beat beyond the signal doesn't raise an IndexError."""
        hr = processing.compute_hr(sig_len=8, qrs_inds=[0, 2, 6, 12], fs=60)

        expected = np.full(8, np.nan)
        expected[3:7] = 60 * 60 / 2
        expected[7:] = 60 * 60 / 4
        np.testing.assert_allclose(hr, expected)

    @pytest.mark.parametrize("qrs_inds", [[2, 8, 8, 15], [2, 8, 5, 15], [2, 8, 8]])
    def test_rejects_unordered_indices(self, qrs_inds):
        """Repeated or decreasing beats raise a ValueError."""
        with pytest.raises(ValueError, match="strictly increasing"):
            processing.compute_hr(sig_len=20, qrs_inds=qrs_inds, fs=1)

    def test_rejects_unordered_array(self):
        """The check also applies to NumPy arrays."""
        with pytest.raises(ValueError, match=r"qrs_inds\[1\] = 8"):
            processing.compute_hr(sig_len=20, qrs_inds=np.array([2, 8, 8]), fs=1)

    def test_rejects_unordered_unsigned(self):
        """Decreasing unsigned indices are caught, although np.diff wraps."""
        qrs_inds = np.array([2, 8, 5], dtype=np.uint32)
        with pytest.raises(ValueError, match=r"qrs_inds\[1\] = 8"):
            processing.compute_hr(sig_len=20, qrs_inds=qrs_inds, fs=1)


class TestCompareAnnotations:
    """Tests for compare_annotations."""

    @pytest.mark.parametrize("offset", [0, 2**63 - 64])
    def test_nearest_detection_and_window_edges(self, offset):
        # 14 is equidistant from 12 and 16. A distance of exactly 3
        # does not count, even at the ends of the detection array.
        ref = offset + np.array([0, 5, 14, 18, 24, 30, 45, 53], dtype=np.int64)
        test = offset + np.array([3, 12, 16, 21, 27, 45, 50], dtype=np.int64)
        result = processing.compare_annotations(ref, test, window_width=3)

        np.testing.assert_array_equal(
            result.matching_sample_nums, [-1, 0, 1, 2, -1, -1, 5, -1]
        )
        np.testing.assert_array_equal(result.unmatched_test_inds, [3, 4, 6])
        assert (result.tp, result.fp, result.fn) == (4, 3, 4)

    @pytest.mark.parametrize(
        "ref, test, width, expected",
        [
            # The later reference wins, the earlier wins, then the earlier ties.
            ([0, 4, 12, 16, 20, 24], [3, 13, 22], 4, [-1, 0, 1, -1, 2, -1]),
            # The losing reference can still use a neighboring detection.
            ([10, 14], [6, 13], 5, [0, 1]),
            ([10, 14], [11, 18], 5, [0, 1]),
            # Repeated detections can be assigned separately.
            ([5, 5, 15, 15], [5, 5, 15], 2, [0, 1, 2, -1]),
        ],
    )
    def test_shared_nearest_detection(self, ref, test, width, expected):
        result = processing.compare_annotations(np.array(ref), np.array(test), width)
        np.testing.assert_array_equal(result.matching_sample_nums, expected)

    def test_repeated_reference_before_match(self):
        """A test annotation beyond both windows can match a later reference."""
        comparator = processing.compare_annotations(
            np.array([10, 10, 100]), np.array([100]), window_width=5
        )

        assert comparator.matching_sample_nums.tolist() == [-1, -1, 0]
        assert (comparator.tp, comparator.fp, comparator.fn) == (1, 0, 2)

    def test_repeated_reference_before_contested_match(self):
        """Earlier unmatched references should not change which reference wins."""
        detected = np.array([100, 101])
        baseline = processing.compare_annotations(
            np.array([99, 100]), detected, window_width=2
        )
        result = processing.compare_annotations(
            np.array([10, 10, 99, 100]), detected, window_width=2
        )
        np.testing.assert_array_equal(
            result.matching_sample_nums[2:], baseline.matching_sample_nums
        )

    def test_test_annotation_matched_once(self):
        """A test annotation isn't matched to two reference annotations."""
        comparator = processing.compare_annotations(
            np.array([0, 2, 4, 5]), np.array([1, 5]), window_width=6
        )

        assert comparator.matching_sample_nums.tolist() == [0, -1, -1, 1]
        assert (comparator.tp, comparator.fp, comparator.fn) == (2, 0, 2)
        assert comparator.positive_predictivity == 1.0

    def test_random_annotations(self):
        """Matches are unique, in order and within the window."""
        rng = np.random.default_rng(0)
        for _ in range(2000):
            ref = np.sort(rng.choice(40, rng.integers(1, 9), replace=False))
            test = np.sort(rng.choice(40, rng.integers(1, 9), replace=False))
            window_width = int(rng.integers(1, 10))
            comparator = processing.compare_annotations(ref, test, window_width)

            matches = comparator.matching_sample_nums
            matched = matches[matches != -1]
            assert np.all(np.diff(matched) > 0)
            assert np.all(np.abs(ref[matches != -1] - test[matched]) < window_width)
            assert 0 <= comparator.fp <= len(test)

    def test_compare_annotations_empty_ref(self):
        """When reference annotations are empty, sensitivity should be NaN."""
        comparator = processing.compare_annotations(
            np.array([]), np.array([10, 20, 30]), 5
        )
        assert math.isnan(comparator.sensitivity)
        assert comparator.positive_predictivity == 0.0

    def test_compare_annotations_empty_test(self):
        """When test annotations are empty, PPV should be NaN."""
        comparator = processing.compare_annotations(
            np.array([10, 20, 30]), np.array([]), 5
        )
        assert comparator.sensitivity == 0.0
        assert math.isnan(comparator.positive_predictivity)

    def test_compare_annotations_both_empty(self):
        """When both annotation arrays are empty, both metrics should be NaN."""
        comparator = processing.compare_annotations(np.array([]), np.array([]), 5)
        assert math.isnan(comparator.sensitivity)
        assert math.isnan(comparator.positive_predictivity)


class TestQrs:
    """Testing QRS detectors"""

    @pytest.mark.parametrize("cpus, processes", [(1, 1), (2, 1), (8, 7)])
    def test_benchmark_mitdb_processes(self, monkeypatch, cpus, processes):
        evaluate = processing.evaluate
        pool = mock.MagicMock()
        pool.return_value.__enter__.return_value.starmap.return_value = [
            processing.compare_annotations(np.array([10]), np.array([10]), 5)
        ]
        monkeypatch.setattr(evaluate, "Pool", pool)
        monkeypatch.setattr(evaluate, "cpu_count", lambda: cpus)
        monkeypatch.setattr(evaluate, "get_record_list", lambda _: ["100"])
        _, sensitivity, _ = evaluate.benchmark_mitdb(None)
        pool.assert_called_once_with(processes)
        assert sensitivity == 1

    @pytest.mark.parametrize(
        "symbols, beats, counts",
        [
            (["+", "N", "+", "V", "~"], [300, 700], (2, 0, 0)),
            (["N", "f", '"', "~", "+"], [100, 300], (1, 1, 1)),
            (["+", "~", '"', "+", "~"], [], (0, 2, 0)),
        ],
    )
    def test_benchmark_mitdb_qrs_references(
        self, tmp_path, monkeypatch, symbols, beats, counts
    ):
        """Select beats by type, regardless of where rhythm and noise labels occur."""
        wfdb.wrann(
            "example",
            "atr",
            np.arange(100, 1000, 200),
            symbol=symbols,
            fs=250,
            write_dir=tmp_path,
        )

        def read_local(record, extension, pn_dir, **kwargs):
            return wfdb.rdann(str(tmp_path / record), extension, **kwargs)

        signal = np.zeros((1000, 1))
        monkeypatch.setattr(processing.evaluate, "rdann", read_local)
        monkeypatch.setattr(
            processing.evaluate, "rdsamp", mock.Mock(return_value=(signal, {"fs": 250}))
        )
        # Keep detections fixed even when they fall on non-beat annotations.
        detector = mock.Mock(return_value=np.array([300, 700]))
        result = processing.evaluate.benchmark_mitdb_record("example", detector, False)
        np.testing.assert_array_equal(result.ref_sample, beats)
        assert (result.tp, result.fp, result.fn) == counts

    @pytest.mark.parametrize(
        ("fs", "width", "minimum"),
        [(360, 0.1, 109), (250, 0.08, 61), (125, 0.032, 16)],
    )
    def test_xqrs_minimum_filter_length(self, fs, width, minimum):
        # The wavelet sets the limit in the first two cases, the bandpass
        # filter in the last. Only the selected samples count.
        signal = np.arange(1000.0)
        conf = processing.XQRS.Conf(qrs_width=width)
        detector = processing.XQRS(signal=signal, fs=fs, conf=conf)
        start = 200
        for length in (8, minimum - 1):
            message = f"at least {minimum} samples.*selected range has {length}"
            with pytest.raises(ValueError, match=message):
                detector.detect(start=start, stop=start + length, verbose=False)
        detector.detect(start=start, stop=start + minimum, verbose=False)

    def test_xqrs(self):
        """Run XQRS detector on record 100 and compare to reference annotations"""
        sig, fields = wfdb.rdsamp("sample-data/100", channels=[0])
        ann_ref = wfdb.rdann("sample-data/100", "atr")

        xqrs = processing.XQRS(sig=sig[:, 0], fs=fields["fs"])
        xqrs.detect()

        comparator = processing.compare_annotations(
            ann_ref.sample[1:], xqrs.qrs_inds, int(0.1 * fields["fs"])
        )

        assert comparator.sensitivity > 0.99
        assert comparator.positive_predictivity > 0.99

    @pytest.mark.parametrize("amplitude, expected", [(1.0, [200, 275]), (0.4, [200])])
    def test_xqrs_t_wave_slopes(self, amplitude, expected):
        # The second pulse falls outside the refractory period but inside
        # the T-wave inspection period. Reject it only at the lower amplitude.
        pulse = np.exp(-0.5 * ((np.arange(500) - 200) / 2) ** 2)
        signal = pulse + amplitude * np.roll(pulse, 75)
        conf = processing.XQRS.Conf(t_inspect_period=0.36)

        for gain in (1, -1, 4):
            beats = processing.xqrs_detect(
                signal=gain * signal, fs=250, conf=conf, learn=False, verbose=False
            )
            np.testing.assert_array_equal(beats, expected)

    def test_xqrs_t_wave_short_window(self):
        # A one-sample half-width gives no slope to compare.
        signal = np.zeros(200)
        signal[[80, 110]] = 1
        conf = processing.XQRS.Conf(qrs_width=0.03, t_inspect_period=0.36)
        beats = processing.xqrs_detect(
            signal=signal, fs=100, conf=conf, learn=False, verbose=False
        )
        assert len(beats) == 2

    def test_xqrs_start_and_stop(self):
        """start and stop select the same samples as sampfrom and sampto."""
        record = wfdb.read_record(
            "sample-data/100", layout="uniform", stop=20000, channels=[0]
        )
        signal = record.signals.values[:, 0]
        new = processing.xqrs_detect(
            signal=signal, fs=360, start=5000, stop=15000, verbose=False
        )
        old = processing.xqrs_detect(
            signal=signal, fs=360, sampfrom=5000, sampto=15000, verbose=False
        )
        positional = processing.xqrs_detect(signal, 360, 5000, 15000, verbose=False)
        np.testing.assert_array_equal(new, old)
        np.testing.assert_array_equal(new, positional)
        assert new.size and new.min() >= 5000 and new.max() < 15000

        xqrs = processing.XQRS(signal=signal, fs=360)
        xqrs.detect(start=5000, stop=15000, verbose=False)
        np.testing.assert_array_equal(xqrs.qrs_indices, new)

        whole = processing.xqrs_detect(signal=signal, fs=360, verbose=False)
        for stop in (None, "end"):
            np.testing.assert_array_equal(
                processing.xqrs_detect(signal=signal, fs=360, stop=stop, verbose=False),
                whole,
            )

    @pytest.mark.parametrize(
        "kwargs", [{"start": 0, "sampfrom": 0}, {"stop": 10, "sampto": 10}]
    )
    def test_xqrs_rejects_both_spellings(self, kwargs):
        with pytest.raises(TypeError, match="cannot specify both"):
            processing.xqrs_detect(signal=np.zeros(10), fs=360, **kwargs)

    def test_xqrs_range_errors_use_the_new_names(self):
        xqrs = processing.XQRS(signal=np.arange(10.0), fs=360)
        with pytest.raises(ValueError, match="'start' cannot be negative"):
            xqrs.detect(start=-1, verbose=False)
        with pytest.raises(ValueError, match="'stop' cannot exceed"):
            xqrs.detect(stop=11, verbose=False)

    @pytest.mark.parametrize(("stop", "learned"), [(17975, False), (18000, True)])
    def test_xqrs_learning_in_selected_range(self, stop, learned):
        # The eighth calibration peak is near sample 17947. Only the longer
        # window leaves a full QRS width (36 samples) to its right.
        record = wfdb.read_record(
            "sample-data/100", layout="uniform", stop=20000, channels=[0]
        )
        signal = record.signals.values[:, 0]
        start = 15840
        ranged = processing.XQRS(signal=signal, fs=360)
        cropped = processing.XQRS(signal=signal[start:stop], fs=360)

        ranged.detect(start=start, stop=stop, verbose=False)
        cropped.detect(verbose=False)

        assert ranged.learned_init_params == learned
        assert cropped.learned_init_params == learned
        np.testing.assert_array_equal(ranged.qrs_indices, cropped.qrs_indices + start)

    def test_xqrs_short_flat_range(self):
        # The selected samples are flat and too short for the bandpass filter.
        signal = np.zeros(10)
        signal[[0, -1]] = 1
        beats = processing.xqrs_detect(
            signal=signal, fs=360, start=1, stop=9, verbose=False
        )
        assert beats.size == 0

    def test_xqrs_empty_range(self, capsys):
        detector = processing.XQRS(signal=np.arange(1000.0), fs=360)
        detector.detect(start=500, stop=500)
        assert detector.qrs_indices.size == 0
        assert "No samples in the selected range" in capsys.readouterr().out

    def test_xqrs_backsearch_checks_each_peak_once(self):
        """Backsearch does not recheck rejected peaks in a gap (issue #352)."""
        sig, fields = wfdb.rdsamp("sample-data/100", channels=[0])
        fs = fields["fs"]
        x = sig[:, 0]
        # Beats, then low-amplitude noise (as from a disconnected lead), then beats
        rng = np.random.default_rng(0)
        gap = 0.01 * rng.standard_normal(120 * fs)
        y = np.concatenate([x[: 30 * fs], gap, x[30 * fs : 60 * fs]])

        xqrs = processing.XQRS(sig=y, fs=fs)
        checked = []
        is_qrs = xqrs._is_qrs

        def spy(peak_num, backsearch=False):
            if backsearch:
                checked.append(peak_num)
            return is_qrs(peak_num, backsearch=backsearch)

        with mock.patch.object(xqrs, "_is_qrs", side_effect=spy):
            xqrs.detect(verbose=False)

        assert len(checked) > 0
        assert len(checked) == len(set(checked))
        # Beats on both sides of the gap are still found
        n_before = np.sum(xqrs.qrs_inds < 30 * fs)
        n_after = np.sum(xqrs.qrs_inds > 150 * fs)
        assert n_before > 30 and n_after > 30

    def test_xqrs_backsearch_skip_assumptions(self):
        """The backsearch skip relies on how XQRS updates its state (#597)."""
        sig, fields = wfdb.rdsamp("sample-data/100", channels=[0])
        fs = fields["fs"]
        x = sig[:, 0]
        rng = np.random.default_rng(0)
        gap = 0.01 * rng.standard_normal(120 * fs)
        # Scaled-down beats after the gap are only found by backsearch
        y = np.concatenate([x[: 30 * fs], gap, 0.4 * x[30 * fs : 60 * fs]])

        xqrs = processing.XQRS(sig=y, fs=fs)
        update_noise = xqrs._update_noise
        update_qrs = xqrs._update_qrs

        def noise_spy(peak_num):
            qrs_thr, last_qrs_ind = xqrs.qrs_thr, xqrs.last_qrs_ind
            update_noise(peak_num)
            # A noise update must not change the result of a backsearch
            assert (xqrs.qrs_thr, xqrs.last_qrs_ind) == (qrs_thr, last_qrs_ind)

        def qrs_spy(peak_num, backsearch=False):
            update_qrs(peak_num, backsearch=backsearch)
            # Peaks up to the current one count as already searched
            assert xqrs.last_qrs_peak_num == xqrs.peak_num

        with (
            mock.patch.object(xqrs, "_update_noise", side_effect=noise_spy),
            mock.patch.object(xqrs, "_update_qrs", side_effect=qrs_spy),
        ):
            xqrs.detect(verbose=False)

        assert len(xqrs.backsearch_qrs_inds) > 0


class TestXQRSDetect:
    """Tests for the xqrs_detect convenience wrapper."""

    def test_xqrs_detect_forwards_learn(self):
        """xqrs_detect forwards its learn argument to XQRS.detect (issue #473)."""
        record = wfdb.read_record("sample-data/100", layout="uniform", channels=[0])

        def fake_detect(self, *args, **kwargs):
            # Stand in for the real detector so xqrs_detect can return.
            self.qrs_inds = np.array([], dtype=int)

        with mock.patch.object(
            processing.XQRS, "detect", autospec=True, side_effect=fake_detect
        ) as mock_detect:
            processing.xqrs_detect(
                signal=record.signals.values[:, 0], fs=record.metadata.fs, learn=False
            )

        assert mock_detect.call_count == 1
        assert mock_detect.call_args.kwargs["learn"] is False


class TestRr2Ann:
    """Tests for rr2ann."""

    def test_times_are_rounded(self, tmp_path, monkeypatch):
        """Times are rounded to the nearest sample, not truncated."""
        monkeypatch.chdir(tmp_path)
        times = np.array([0.29, 0.57, 1.13])
        processing.hr.rr2ann(times, "t", "atr", fs=100, as_time=True)

        ann = wfdb.rdann("t", "atr")
        np.testing.assert_array_equal(ann.sample, [29, 57, 113])

    def test_intervals_with_symbols(self, tmp_path, monkeypatch):
        """Intervals with a column of symbols are summed into samples."""
        monkeypatch.chdir(tmp_path)
        rr_array = np.array([[4, 17, 18], ["V", "N", "V"]]).T
        processing.hr.rr2ann(rr_array, "t", "atr")

        ann = wfdb.rdann("t", "atr")
        np.testing.assert_array_equal(ann.sample, [4, 21, 39])
        assert ann.symbol == ["V", "N", "V"]

    def test_times_with_symbols(self, tmp_path, monkeypatch):
        """Times with a column of symbols, as in the docstring example."""
        monkeypatch.chdir(tmp_path)
        rr_array = np.array([[0.2, 0.6, 1.3], ["V", "N", "V"]]).T
        processing.hr.rr2ann(rr_array, "t", "atr", fs=100, as_time=True)

        ann = wfdb.rdann("t", "atr")
        np.testing.assert_array_equal(ann.sample, [20, 60, 130])
        assert ann.symbol == ["V", "N", "V"]

    def test_fractional_intervals(self, tmp_path, monkeypatch):
        """Fractional intervals are summed before rounding, with halves up."""
        monkeypatch.chdir(tmp_path)
        processing.hr.rr2ann(np.array([4.5, 4.5, 4.5]), "t", "atr")
        np.testing.assert_array_equal(wfdb.rdann("t", "atr").sample, [5, 9, 14])

        rr_array = np.array([[4.5, 4.5, 4.5], ["V", "N", "V"]]).T
        processing.hr.rr2ann(rr_array, "t", "atr")
        np.testing.assert_array_equal(wfdb.rdann("t", "atr").sample, [5, 9, 14])

    @pytest.mark.parametrize(
        "intervals, expected",
        [
            ([0.5] * 6, [1, 1, 2, 2, 3, 3]),
            ([72.5] * 3, [73, 145, 218]),
            ([4.5, 4.5, 4.5], [5, 9, 14]),
        ],
    )
    def test_half_sample_intervals_round_up(
        self, tmp_path, monkeypatch, intervals, expected
    ):
        """Half-sample cumulative intervals round up, matching WFDB C."""
        monkeypatch.chdir(tmp_path)
        processing.hr.rr2ann(intervals, "t", "atr")
        ann = wfdb.read_annotations(tmp_path / "t.atr")
        np.testing.assert_array_equal(ann.sample, expected)

    def test_half_sample_times_round_up(self, tmp_path, monkeypatch):
        """Half-sample times round up, matching WFDB C."""
        monkeypatch.chdir(tmp_path)
        times = np.array([0.1, 0.3, 0.5])
        processing.hr.rr2ann(times, "t", "atr", fs=25, as_time=True)
        ann = wfdb.read_annotations(tmp_path / "t.atr")
        np.testing.assert_array_equal(ann.sample, [3, 8, 13])

    def test_zero_time_kept(self, tmp_path, monkeypatch):
        """A time of zero is kept when as_time is True."""
        monkeypatch.chdir(tmp_path)
        times = np.array([0.0, 0.1, 0.3])
        processing.hr.rr2ann(times, "t", "atr", fs=25, as_time=True)
        ann = wfdb.read_annotations(tmp_path / "t.atr")
        np.testing.assert_array_equal(ann.sample, [0, 3, 8])

    @pytest.mark.parametrize(
        "intervals, expected",
        [
            ([100, 0, 100], [100, 200]),
            ([100, -50, 100], [100, 200]),
        ],
    )
    def test_skips_non_positive_intervals(
        self, tmp_path, monkeypatch, intervals, expected
    ):
        """Zero and negative intervals are skipped, matching WFDB C."""
        monkeypatch.chdir(tmp_path)
        processing.hr.rr2ann(intervals, "t", "atr")
        ann = wfdb.read_annotations(tmp_path / "t.atr")
        np.testing.assert_array_equal(ann.sample, expected)

    @pytest.mark.parametrize("bad_value", [np.nan, np.inf, -np.inf])
    @pytest.mark.parametrize("as_time", [False, True])
    def test_rejects_non_finite_values(self, tmp_path, monkeypatch, bad_value, as_time):
        """Non-finite intervals and times raise ValueError."""
        monkeypatch.chdir(tmp_path)
        with pytest.raises(ValueError, match="finite"):
            processing.hr.rr2ann([1.0, bad_value, 2.0], "t", "atr", as_time=as_time)

    def test_skips_non_positive_intervals_with_symbols(self, tmp_path, monkeypatch):
        """Symbols are skipped along with zero and negative intervals."""
        monkeypatch.chdir(tmp_path)
        rr_array = np.array([[100, 0, -5, 50], ["N", "V", "S", "N"]]).T
        processing.hr.rr2ann(rr_array, "t", "atr")

        ann = wfdb.read_annotations(tmp_path / "t.atr")
        np.testing.assert_array_equal(ann.sample, [100, 150])
        assert ann.symbol == ["N", "N"]

    @pytest.mark.parametrize("rr_array", [np.array([]), np.empty((0, 2)), [0, -1, 0]])
    def test_empty_after_filtering(self, tmp_path, monkeypatch, rr_array):
        """Empty or non-positive inputs write an empty annotation file."""
        monkeypatch.chdir(tmp_path)
        processing.hr.rr2ann(rr_array, "t", "atr")

        ann = wfdb.read_annotations(tmp_path / "t.atr")
        assert ann.sample.size == 0
        assert ann.symbol == []


@pytest.mark.parametrize("fs", [0, -1, -360.0, np.nan, np.inf, -np.inf, None, True])
def test_compute_hr_invalid_fs(fs):
    with pytest.raises(ValueError, match="positive finite sampling frequency"):
        processing.compute_hr(n_samples=100, qrs_indices=np.array([10, 50]), fs=fs)


@pytest.mark.parametrize("n_samples", [-1, -10, 1.5, True])
def test_compute_hr_invalid_n_samples(n_samples):
    with pytest.raises(ValueError, match="n_samples must be a non-negative integer"):
        processing.compute_hr(
            n_samples=n_samples, qrs_indices=np.array([10, 50]), fs=360
        )
