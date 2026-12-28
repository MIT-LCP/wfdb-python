"""XQRS detection thresholds given in mV, across sampling frequencies."""

import numpy as np
import pytest

import wfdb
from wfdb import processing

BEATS = np.arange(1, 19)


def ecg(fs, amplitude):
    """Return 20 seconds of narrow beats, one per second."""
    time = np.arange(20 * fs) / fs
    return amplitude * sum(np.exp(-0.5 * ((time - b) / 0.012) ** 2) for b in BEATS)


@pytest.mark.parametrize("lead", ["i", "avl"])
def test_xqrs_detects_beats_when_learning_fails(lead):
    """Leads that the detector cannot learn from still have their beats found."""
    record = wfdb.read_record("sample-data/s0010_re", layout="uniform")
    names = [channel.logical.name for channel in record.metadata.channels]
    signals = dict(zip(names, record.signals.values.T))
    fs = record.metadata.fs
    expected = processing.xqrs_detect(signals["v2"], fs, verbose=False)

    detector = processing.XQRS(signal=signals[lead], fs=fs)
    detector.detect(verbose=False)

    assert not detector.learned_init_params
    assert len(detector.qrs_indices) == len(expected) == 52
    np.testing.assert_allclose(detector.qrs_indices, expected, atol=0.05 * fs)


@pytest.mark.parametrize("fs", [125, 250, 360, 500, 1000, 2000])
def test_xqrs_default_threshold_does_not_depend_on_fs(fs):
    """The default threshold finds the same beats at every sampling frequency."""
    beats = processing.xqrs_detect(ecg(fs, 0.3), fs, learn=False, verbose=False)

    np.testing.assert_allclose(beats / fs, BEATS, atol=0.02)


@pytest.mark.parametrize("fs", [125, 250, 360, 500, 1000, 2000])
@pytest.mark.parametrize("learn", [True, False])
def test_xqrs_minimum_threshold_is_in_mv(fs, learn):
    """The minimum keeps beats well above it and rejects beats well below it."""
    conf = processing.XQRS.Conf(qrs_thr_init=0.3, qrs_thr_min=0.3)

    def detect(amplitude):
        return processing.xqrs_detect(
            ecg(fs, amplitude), fs, conf=conf, learn=learn, verbose=False
        )

    np.testing.assert_allclose(detect(1) / fs, BEATS, atol=0.02)
    assert len(detect(0.1)) == 0
