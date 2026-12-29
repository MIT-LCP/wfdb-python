"""Peak correction in signals with missing samples."""

import numpy as np
import pytest

import wfdb
from wfdb import processing


@pytest.fixture(scope="module")
def ecg():
    """Return the first 30,000 samples of one ECG channel, and its beats."""
    record = wfdb.read_record(
        "sample-data/100", layout="uniform", stop=30000, channels=[0]
    )
    signal = record.signals.values[:, 0]
    return signal, processing.gqrs_detect(signal, fs=360)


@pytest.mark.parametrize("peak_dir", ["up", "down", "both", "compare"])
@pytest.mark.parametrize("length", [1, 100, 2000])
def test_missing_samples_do_not_move_other_peaks(ecg, peak_dir, length):
    signal, beats = ecg
    expected = processing.correct_peaks(signal, beats, 36, 150, peak_dir)
    start = beats[20] + 3
    stop = start + length
    signal = signal.copy()
    signal[start:stop] = np.nan
    original = signal.copy()

    peaks = processing.correct_peaks(signal, beats, 36, 150, peak_dir)

    # Smoothing and the search reach half a window and the radius beyond the gap
    away = (beats < start - 111) | (beats >= stop + 111)
    np.testing.assert_array_equal(peaks[away], expected[away])
    np.testing.assert_array_equal(signal, original)


@pytest.mark.parametrize(
    ("peak_dir", "expected"), [("up", 12), ("down", 8), ("both", 12), ("compare", 12)]
)
def test_peak_is_never_a_missing_sample(peak_dir, expected):
    signal = np.zeros(100)
    signal[[8, 12]] = [-3, 5]
    signal[[9, 10, 60]] = np.nan

    peaks = processing.correct_peaks(signal, [10], 5, 9, peak_dir)

    np.testing.assert_array_equal(peaks, [expected])


@pytest.mark.parametrize("peak_dir", ["up", "down", "both", "compare"])
@pytest.mark.parametrize("signal", [np.zeros(100), np.full(100, np.nan)])
def test_peak_without_samples_nearby_is_kept(peak_dir, signal):
    signal = signal.copy()
    signal[:20] = np.nan

    peaks = processing.correct_peaks(signal, [2, 10], 5, 9, peak_dir)

    np.testing.assert_array_equal(peaks, [2, 10])


@pytest.mark.parametrize(("peak_up", "expected"), [(True, 12), (False, 8)])
def test_shift_peaks_skips_missing_samples(peak_up, expected):
    signal = np.zeros(30)
    signal[[8, 12]] = [-3, 5]
    signal[[9, 10]] = np.nan

    peaks = processing.peaks.shift_peaks(signal, np.array([10]), 5, peak_up)

    np.testing.assert_array_equal(peaks, [expected])


@pytest.mark.parametrize(
    ("peak_up", "expected"),
    [(True, [9, 1, 5, 9, 12, 1]), (False, [8, 0, 5, 8, 11, 2])],
)
def test_shift_peaks_across_batches(monkeypatch, peak_up, expected):
    # Two complete windows per batch, interleaved with clipped windows.
    monkeypatch.setattr(processing.peaks, "_PEAK_BLOCK_SIZE", 6)
    signal = np.array([0, 4, -2, 1, np.nan, np.nan, np.nan, 0, -3, 5, 5, -1, 2])
    signal.flags.writeable = False
    guesses = np.array([9, 0, 5, 9, 12, 1], dtype=np.uint16)

    peaks = processing.peaks.shift_peaks(signal, guesses, 1, peak_up)

    np.testing.assert_array_equal(peaks, expected)


def test_shift_peaks_window_wider_than_signal():
    signal = np.array([0, 2, 2, np.nan, 1])
    peaks = processing.peaks.shift_peaks(signal, [4, 0, 2], 10, True)
    np.testing.assert_array_equal(peaks, [1, 1, 1])
