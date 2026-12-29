"""Length contract of the moving average filter."""

import numpy as np
import pytest

from wfdb.processing import correct_peaks
from wfdb.processing.basic import smooth


@pytest.mark.parametrize("n, window_size", [(5, 9), (5, 6), (1, 3), (100, 150)])
def test_length_with_window_longer_than_signal(n, window_size):
    sig = np.arange(float(n))
    assert smooth(sig, window_size).shape == (n,)


@pytest.mark.parametrize("n, window_size", [(5, 9), (5, 6), (6, 9), (20, 25)])
def test_values_are_centered_slice_of_full_convolution(n, window_size):
    sig = np.arange(1.0, n + 1)
    box = np.ones(window_size) / window_size
    full = np.convolve(sig, box, mode="full")
    start = (len(full) - n) // 2
    np.testing.assert_allclose(smooth(sig, window_size), full[start : start + n])


@pytest.mark.parametrize("n, window_size", [(5, 1), (5, 3), (5, 5), (50, 7), (50, 8)])
def test_unchanged_when_window_fits(n, window_size):
    sig = np.random.default_rng(0).normal(size=n)
    box = np.ones(window_size) / window_size
    np.testing.assert_array_equal(
        smooth(sig, window_size), np.convolve(sig, box, mode="same")
    )


def test_correct_peaks_with_signal_shorter_than_window():
    sig = np.zeros(100)
    sig[40] = 1.0
    peaks = correct_peaks(
        sig,
        peak_inds=np.array([38]),
        search_radius=5,
        smooth_window_size=150,
        peak_dir="up",
    )
    np.testing.assert_array_equal(peaks, [40])



@pytest.mark.parametrize(
    "window_size", [True, False, 1.5, "3", None, 0, -1]
)
def test_smooth_rejects_invalid_window_size(window_size):
    sig = np.arange(5.0)
    with pytest.raises(
        ValueError, match="window_size must be an integer >= 1"
    ):
        smooth(sig, window_size)


@pytest.mark.parametrize("window_size", [1, 3, np.int64(3)])
def test_smooth_accepts_integer_window_size(window_size):
    sig = np.arange(5.0)
    assert smooth(sig, window_size).shape == (5,)
