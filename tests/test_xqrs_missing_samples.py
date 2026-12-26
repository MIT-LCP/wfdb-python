"""XQRS detection in signals with missing samples."""

import numpy as np
import pytest

import wfdb
from wfdb import processing


@pytest.fixture(scope="module")
def ecg():
    """Return the first 100,000 samples of one ECG channel, and its beats."""
    record = wfdb.read_record(
        "sample-data/100", layout="uniform", stop=100000, channels=[0]
    )
    signal = record.signals.values[:, 0]
    return signal, processing.xqrs_detect(signal=signal, fs=360, verbose=False)


@pytest.mark.parametrize(
    ("start", "stop"),
    [
        (5000, 5001),
        (5000, 5100),
        (0, 400),
        (99000, 100000),
        (20000, 60000),
    ],
)
def test_xqrs_finds_beats_around_missing_samples(ecg, start, stop):
    """A gap must not affect the beats before and after it."""
    signal, beats = ecg
    signal = signal.copy()
    signal[start:stop] = np.nan
    original = signal.copy()

    detected = processing.xqrs_detect(signal=signal, fs=360, verbose=False)

    margin = 36
    expected = beats[(beats < start - margin) | (beats >= stop + margin)]
    outside = detected[(detected < start - margin) | (detected >= stop + margin)]
    np.testing.assert_allclose(outside, expected, atol=2)
    np.testing.assert_array_equal(signal, original)


def test_xqrs_missing_samples_with_offset(ecg):
    """The gap is found relative to the first sample to detect beats in."""
    signal, beats = ecg
    signal = signal.copy()
    signal[20000:30000] = np.nan

    detected = processing.xqrs_detect(
        signal=signal, fs=360, sampfrom=10000, sampto=50000, verbose=False
    )

    assert not np.any((detected >= 20036) & (detected < 29964))
    expected = beats[(beats >= 30036) & (beats < 49900)]
    after = detected[(detected >= 30036) & (detected < 49900)]
    np.testing.assert_allclose(after, expected, atol=2)


def test_xqrs_finds_no_beats_in_a_long_gap():
    """What is left of the filter output in a gap must not become beats."""
    record = wfdb.read_record(
        "sample-data/multi-segment/s25047/s25047-2704-05-04-10-44",
        layout="uniform",
        channel_names=["II"],
    )
    signal = record.signals.values[:, 0]
    missing = np.isnan(signal)

    detected = processing.xqrs_detect(signal=signal, fs=125, verbose=False)

    assert len(detected) > 5000
    # Only beats next to a gap, or in a very short one
    assert missing[detected].sum() < 20


def test_xqrs_all_samples_missing(capsys):
    """A signal without any samples has no beats."""
    detected = processing.xqrs_detect(signal=np.full(5000, np.nan), fs=360)

    assert len(detected) == 0
    assert "All samples are missing" in capsys.readouterr().out
