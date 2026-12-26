"""GQRS detection in signals with missing samples."""

import numpy as np
import pytest

import wfdb
from wfdb import processing


@pytest.fixture(scope="module")
def record():
    """Return the first 100,000 samples of one ECG channel."""
    return wfdb.rdrecord("sample-data/100", channels=[0], sampto=100000)


@pytest.mark.parametrize(
    ("start", "stop"),
    [(20750, 20950), (20150, 22150), (0, 2000), (97000, 100000)],
)
def test_gqrs_holds_last_valid_sample(record, start, stop):
    """A gap gives the same beats as a signal that stays constant there."""
    signal = record.p_signal[:, 0].copy()
    held = signal.copy()
    held[start:stop] = signal[start - 1] if start else signal[stop]
    signal[start:stop] = np.nan
    original = signal.copy()

    detected = processing.gqrs_detect(signal=signal, fs=record.fs)

    expected = processing.gqrs_detect(signal=held, fs=record.fs)
    np.testing.assert_array_equal(detected, expected)
    np.testing.assert_array_equal(signal, original)


def test_gqrs_finds_no_beats_in_gaps(record):
    """The edges of a gap are not beats."""
    signal = record.p_signal[:, 0].copy()
    beats = processing.gqrs_detect(signal=signal, fs=record.fs)
    missing = np.zeros(len(signal), dtype=bool)
    for start in range(5000, 95000, 10000):
        missing[start : start + 2000] = True
    signal[missing] = np.nan

    detected = processing.gqrs_detect(signal=signal, fs=record.fs)

    # Every detection is within 0.1 seconds of a beat of the complete signal
    distance = np.abs(detected[:, np.newaxis] - beats).min(axis=1)
    assert distance.max() <= 36


def test_gqrs_all_samples_missing():
    """A signal without any samples has no beats."""
    detected = processing.gqrs_detect(signal=np.full(5000, np.nan), fs=360)

    assert len(detected) == 0
