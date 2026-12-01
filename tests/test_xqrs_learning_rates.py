"""XQRS morphology learning across sampling frequencies."""

import numpy as np
import pytest

import wfdb
from wfdb import processing


@pytest.mark.parametrize("fs", [360, 1000])
@pytest.mark.parametrize("qrs_sigma", [0.008, 0.012])
def test_xqrs_learns_from_narrow_and_broad_qrs(fs, qrs_sigma):
    """The calibration wavelet scales with QRS duration, not sample count."""
    time = np.arange(20 * fs) / fs
    signal = sum(
        np.exp(-0.5 * ((time - beat) / qrs_sigma) ** 2) for beat in range(1, 19)
    )

    detector = processing.XQRS(signal=signal, fs=fs)
    detector.detect(verbose=False)

    assert detector.learned_init_params
    np.testing.assert_allclose(detector.qrs_indices / fs, np.arange(1, 19), atol=0.02)


def test_xqrs_learns_noisy_1000_hz_signal():
    """A narrow calibration wavelet avoids excess detections in noise."""
    fs = 1000
    time = np.arange(20 * fs) / fs
    signal = sum(np.exp(-0.5 * ((time - beat) / 0.008) ** 2) for beat in range(1, 19))
    signal += 0.1 * np.random.default_rng(389).standard_normal(len(signal))

    detector = processing.XQRS(signal=signal, fs=fs)
    detector.detect(verbose=False)

    assert detector.learned_init_params
    np.testing.assert_allclose(detector.qrs_indices / fs, np.arange(1, 19), atol=0.02)


@pytest.mark.parametrize(
    ("record_name", "expected_beats"),
    [
        ("multi-segment/s00001/3975656_0001", 64),
        ("multi-segment/s25047/3234460_0017", 61),
    ],
)
def test_xqrs_preserves_125_hz_ecg_detection(record_name, expected_beats):
    """Narrow calibration wavelets must not lose beats at lower rates."""
    record = wfdb.rdrecord(f"sample-data/{record_name}")
    detector = processing.XQRS(signal=record.p_signal[:, 0], fs=record.fs)

    # Flat portions can produce zero-norm candidate segments in XQRS.
    with np.errstate(divide="ignore", invalid="ignore"):
        detector.detect(verbose=False)

    assert detector.learned_init_params
    assert len(detector.qrs_indices) == expected_beats
