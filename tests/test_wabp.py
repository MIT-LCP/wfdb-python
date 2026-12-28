"""Tests for the arterial blood pressure pulse detector."""

from pathlib import Path

import numpy as np
import pytest

import wfdb
from wfdb.processing import wabp_detect

# Onsets that WFDB 10.7.0's ``wabp`` finds in the first 30000 samples of the
# ABP signal of record 12726, with the record's baseline set to 0
WABP_ONSETS = Path("tests/target-output/12726-wabp")


@pytest.fixture(scope="module")
def record():
    return wfdb.read_record(
        "sample-data/12726", layout="uniform", stop=30000, channels=[0]
    )


@pytest.fixture(scope="module")
def abp(record):
    return record.signals.values[:, 0]


@pytest.fixture(scope="module")
def expected():
    return np.loadtxt(WABP_ONSETS, dtype=int)


@pytest.fixture(scope="module")
def detect(record):
    """Run the detector with the gain of the record."""
    calibration = record.metadata.signals[0]

    def run(signal, fs=record.metadata.fs):
        return wabp_detect(signal, fs, adc_gain=calibration.adc_gain)

    return run


def test_matches_wabp(detect, abp, expected):
    np.testing.assert_array_equal(detect(abp), expected)


def test_without_gain(record, abp, expected):
    onsets = wabp_detect(abp, record.metadata.fs)

    assert onsets.size == expected.size
    assert np.abs(onsets - expected).max() <= 2


def test_missing_samples_hold_the_last_value(detect, abp):
    signal = abp.copy()
    signal[10000:10500] = np.nan
    held = abp.copy()
    held[10000:10500] = abp[9999]

    np.testing.assert_array_equal(detect(signal), detect(held))


def test_leading_missing_samples_are_not_a_pulse(detect, abp):
    signal = abp.copy()
    signal[:100] = np.nan

    onsets = detect(signal)

    np.testing.assert_array_equal(onsets, detect(abp[100:]) + 100)
    assert 100 not in onsets


@pytest.mark.parametrize("gap", [2000, 15000])
def test_a_long_gap_at_the_start_does_not_disturb_learning(detect, abp, gap):
    # 8 seconds or more: all of the learning period
    signal = np.concatenate([np.full(gap, np.nan), abp])

    np.testing.assert_array_equal(detect(signal), detect(abp) + gap)


@pytest.mark.parametrize(("fs", "enough"), [(62.5, 1100), (50, 1100), (250, 2100)])
def test_how_long_a_signal_must_be(abp, fs, enough):
    # 8 seconds, and 1000 samples where those take longer
    assert wabp_detect(abp[: enough - 200], fs).size == 0
    assert wabp_detect(abp[:enough], fs).size > 0


@pytest.mark.parametrize("fs", [0.01, 0.05, 1 / 16.1])
def test_too_slow_to_learn(abp, fs):
    onsets = wabp_detect(abp, fs)

    assert onsets.size == 0
    assert onsets.dtype.kind == "i"


def test_above_512_hz(detect, abp):
    # wabp stops here: its buffer holds less than the 8 seconds it averages
    onsets = detect(np.repeat(abp, 4), fs=1000)

    assert onsets.size > 100
    assert np.all(np.diff(onsets) > 250)


@pytest.mark.parametrize(
    "signal",
    [
        np.array([]),
        np.full(5000, np.nan),
        np.full(5000, 80.0),
        np.linspace(60, 120, 500),
    ],
    ids=["empty", "all-missing", "flat", "short"],
)
def test_no_pulses(signal):
    onsets = wabp_detect(signal, 125)

    assert onsets.size == 0
    assert onsets.dtype.kind == "i"


@pytest.mark.parametrize(
    "arguments, message",
    [
        ({"signal": np.zeros((10, 1)), "fs": 125}, "1d"),
        ({"signal": np.zeros(10), "fs": 0}, "fs"),
        ({"signal": np.zeros(10), "fs": np.inf}, "fs"),
        ({"signal": np.zeros(10), "fs": 125, "adc_gain": 0}, "adc_gain"),
        ({"signal": np.zeros(10), "fs": 125, "adc_gain": np.inf}, "adc_gain"),
    ],
)
def test_invalid_arguments(arguments, message):
    with pytest.raises(ValueError, match=message):
        wabp_detect(**arguments)
