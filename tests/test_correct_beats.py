"""Tests for removing extra beats and filling missed beats."""

import tracemalloc

import numpy as np
import pytest

import wfdb
from wfdb import processing

FS = 250
RR = 200


def make_ecg(beats, amplitudes=None, n_samples=None, seed=0):
    """Return a synthetic ECG with a QRS spike and a T wave at each beat."""
    n_samples = n_samples or int(max(beats)) + RR
    t = np.arange(n_samples)
    signal = np.random.default_rng(seed).normal(0, 0.01, n_samples)
    if amplitudes is None:
        amplitudes = np.ones(len(beats))
    for beat, amplitude in zip(beats, amplitudes):
        signal += amplitude * np.exp(-0.5 * ((t - beat) / (0.01 * FS)) ** 2)
        signal += 0.25 * np.exp(-0.5 * ((t - beat - 0.3 * FS) / (0.04 * FS)) ** 2)
    return signal


def regular_beats(n=60):
    return np.arange(1, n + 1) * RR


@pytest.mark.parametrize("half_width", [2, 4, 10, 60])
def test_beat_amplitudes_across_batches(monkeypatch, half_width):
    # Force small batches, including a final partial batch and wide windows.
    monkeypatch.setattr(processing.peaks, "_PEAK_BLOCK_SIZE", 20)
    signal = np.random.default_rng(2).normal(size=100)[::-1]
    beats = np.array([0, 1, 8, 13, 21, 30, 45, 63, 87, 98, 99])
    expected = [
        np.ptp(signal[max(0, b - half_width) : b + half_width + 1]) for b in beats
    ]
    actual = processing.peaks._beat_amplitudes(signal, beats, half_width)
    np.testing.assert_array_equal(actual, expected)


def test_t_wave_detection_is_removed():
    beats = regular_beats()
    signal = make_ecg(beats)
    detected = np.sort(np.append(beats, beats[20] + int(0.3 * FS)))
    np.testing.assert_array_equal(processing.correct_beats(signal, detected, FS), beats)


def test_detection_in_noise_is_removed():
    beats = regular_beats()
    signal = make_ecg(beats)
    detected = np.sort(np.append(beats, beats[30] + 40))
    np.testing.assert_array_equal(processing.correct_beats(signal, detected, FS), beats)


def test_premature_beat_with_compensatory_pause_is_kept():
    """A premature beat followed by a pause does not merge into one interval."""
    beats = regular_beats()
    premature = beats[25] + int(0.4 * RR)
    true_beats = np.sort(np.append(np.delete(beats, 26), premature))
    signal = make_ecg(true_beats, amplitudes=np.where(true_beats == premature, 0.3, 1))
    np.testing.assert_array_equal(
        processing.correct_beats(signal, true_beats, FS), true_beats
    )


def test_interpolated_beat_with_similar_amplitude_is_kept():
    """An extra beat between two normal ones is kept if it is nearly as large."""
    beats = regular_beats()
    interpolated = beats[25] + int(0.45 * RR)
    true_beats = np.sort(np.append(beats, interpolated))
    signal = make_ecg(
        true_beats, amplitudes=np.where(true_beats == interpolated, 0.8, 1)
    )
    np.testing.assert_array_equal(
        processing.correct_beats(signal, true_beats, FS), true_beats
    )


def test_missed_beat_is_filled_only_when_asked():
    beats = regular_beats()
    signal = make_ecg(beats)
    detected = np.delete(beats, 40)
    np.testing.assert_array_equal(
        processing.correct_beats(signal, detected, FS), detected
    )
    filled = processing.correct_beats(signal, detected, FS, fill_missed=True)
    assert len(filled) == len(beats)
    assert np.max(np.abs(filled - beats)) <= 2


def test_pause_without_a_beat_is_not_filled():
    beats = np.delete(regular_beats(), 40)
    signal = make_ecg(beats)
    np.testing.assert_array_equal(
        processing.correct_beats(signal, beats, FS, fill_missed=True), beats
    )


@pytest.mark.parametrize("length", [1, 10])
def test_missing_samples_do_not_hide_beats(length):
    """Gaps near a missed or extra beat do not stop it from being corrected."""
    beats = regular_beats()
    signal = make_ecg(beats)
    # In the QRS window of the beat before, and between the beats
    for gap in (beats[39] + 8, beats[40] - 30, beats[20] + 8):
        signal[gap : gap + length] = np.nan
    original = signal.copy()
    detected = np.sort(np.append(np.delete(beats, 40), beats[20] + int(0.3 * FS)))

    filled = processing.correct_beats(signal, detected, FS, fill_missed=True)

    assert len(filled) == len(beats)
    assert np.max(np.abs(filled - beats)) <= 2
    np.testing.assert_array_equal(signal, original)


def test_gap_interpolation(monkeypatch):
    # A single finite sample can border two gaps.
    signal = np.array([np.nan, 1, 2, 3, np.inf, np.nan, 9, -np.inf, 5, np.nan])
    signal.flags.writeable = False

    def check_amplitudes(filled, beats, half_width):
        np.testing.assert_array_equal(filled, [1, 1, 2, 3, 5, 7, 9, 7, 5, 5])
        return np.ones(len(beats))

    monkeypatch.setattr(processing.peaks, "_beat_amplitudes", check_amplitudes)
    processing.correct_beats(signal, [1, 6, 8], FS)


def test_sparse_gaps_do_not_require_all_valid_indices():
    signal = np.zeros(1_000_000)
    signal[::100_000] = np.nan
    tracemalloc.start()
    try:
        processing.correct_beats(signal, [100, 300, 500], FS)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    # Allow a signal copy and masks, but not another full array of indices.
    assert peak < 2 * signal.nbytes


def test_signal_without_valid_samples():
    beats = np.delete(regular_beats(), 40)
    signal = np.full(beats[-1] + RR, np.nan)
    np.testing.assert_array_equal(
        processing.correct_beats(signal, beats, FS, fill_missed=True), beats
    )


def test_flat_signal_does_not_remove_beats():
    """Zero amplitude is not evidence that a beat is extra."""
    beats = [100, 200, 300, 340, 400, 500, 600, 700, 800]
    np.testing.assert_array_equal(
        processing.correct_beats(np.zeros(1000), beats, FS), beats
    )


def test_flat_signal_does_not_fill_beats():
    """Zero amplitude is not evidence of a missed beat."""
    beats = [100, 200, 300, 500, 600, 700, 800, 900]
    np.testing.assert_array_equal(
        processing.correct_beats(np.zeros(1000), beats, FS, fill_missed=True), beats
    )


def test_input_is_sorted_and_not_modified():
    beats = regular_beats()
    signal = make_ecg(beats)
    detected = np.concatenate([beats[::-1], beats[:3]])
    original = detected.copy()
    result = processing.correct_beats(signal, detected, FS)
    np.testing.assert_array_equal(result, beats)
    np.testing.assert_array_equal(detected, original)
    assert result.dtype == np.intp


@pytest.mark.parametrize("n_beats", [0, 1, 3])
def test_few_beats_are_returned_unchanged(n_beats):
    beats = regular_beats()[:n_beats]
    signal = make_ecg(regular_beats())
    np.testing.assert_array_equal(
        processing.correct_beats(signal, beats, FS, fill_missed=True), beats
    )


def test_whole_float_indices_and_lists_are_accepted():
    beats = regular_beats()
    signal = make_ecg(beats)
    result = processing.correct_beats(list(signal), list(beats.astype(float)), FS)
    np.testing.assert_array_equal(result, beats)


@pytest.mark.parametrize(
    ("signal", "beats", "fs", "error"),
    [
        (np.zeros((10, 2)), [1], FS, ValueError),
        (np.zeros(10), [[1]], FS, ValueError),
        (np.zeros(10), [10], FS, ValueError),
        (np.zeros(10), [-1], FS, ValueError),
        (np.zeros(10), [1.5], FS, TypeError),
        (np.zeros(10), [1], 0, ValueError),
        (np.zeros(10), [1], np.inf, ValueError),
    ],
)
def test_invalid_input(signal, beats, fs, error):
    with pytest.raises(error):
        processing.correct_beats(signal, beats, fs)


def test_record_100_keeps_its_beats():
    """On a record with few detection errors, no reference beat is lost."""
    signal, fields = wfdb.rdsamp("sample-data/100", channels=[0], sampto=108000)
    reference = wfdb.rdann("sample-data/100", "atr", sampto=108000)
    beats = processing.xqrs_detect(signal[:, 0], fields["fs"], verbose=False)
    corrected = processing.correct_beats(
        signal[:, 0], beats, fields["fs"], fill_missed=True
    )
    qrs = reference.sample[np.isin(reference.symbol, ["N", "A", "V"])]
    before = processing.compare_annotations(qrs, beats, int(0.1 * fields["fs"]))
    after = processing.compare_annotations(qrs, corrected, int(0.1 * fields["fs"]))
    assert after.tp >= before.tp
    assert after.fp <= before.fp


@pytest.mark.parametrize("offset", [-30, 30])
def test_extra_detection_next_to_the_first_beat_is_removed(offset):
    """A short interval at the start must not become its own median."""
    beats = regular_beats()
    signal = make_ecg(beats)
    detected = np.sort(np.append(beats, beats[0] + offset))
    np.testing.assert_array_equal(processing.correct_beats(signal, detected, FS), beats)


@pytest.mark.parametrize("offset", [-30, 30])
def test_extra_detection_next_to_the_last_beat_is_removed(offset):
    """A short interval at the end must not become its own median."""
    beats = regular_beats()
    signal = make_ecg(beats)
    detected = np.sort(np.append(beats, beats[-1] + offset))
    np.testing.assert_array_equal(processing.correct_beats(signal, detected, FS), beats)
