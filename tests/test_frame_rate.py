"""Tests for choosing a frame rate."""

import datetime
import fractions
import warnings

import numpy as np
import pytest

import wfdb


@pytest.mark.parametrize(
    ("rates", "expected"),
    [
        ([250], 250.0),
        ([500, 250, 125, 62.5], 62.5),
        ([500, 200], 100.0),
        ([360, 360], 360.0),
        ([1000 / 3, 2000 / 3], 1000 / 3),
        ([0.5, 1.5], 0.5),
        ([np.float64(128), np.int64(256)], 128.0),
        ([fractions.Fraction(125, 2), 125], 62.5),
        ([np.float32(1000 / 3), 500], 500 / 3),
        ([np.float32(1000 / 3)], 1000 / 3),
        ([np.float16(62.5), np.float32(125)], 62.5),
        ([np.float32(0.1), 1], 0.1),
        ([0.1, 0.3], 0.1),
        ([250.5, 125.25], 125.25),
    ],
)
def test_frame_rate(rates, expected):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert wfdb.frame_rate(rates) == pytest.approx(expected, rel=1e-12)


def test_rounded_frequency_warns():
    """A frame rate far below the slowest signal suggests a rounded value."""
    with pytest.warns(UserWarning, match=r"only 4 Hz.*256 Hz: 64"):
        assert wfdb.frame_rate([500, 256]) == 4.0
    with pytest.raises(ValueError, match="only 4 Hz"):
        wfdb.frame_rate([500, 256], strict=True)


def test_rounded_float32_frequency_warns():
    """A float32 rate is read only to its own precision, not beyond it."""
    with pytest.warns(UserWarning, match="only 0.01 Hz"):
        assert wfdb.frame_rate([np.float32(250.01), 500]) == pytest.approx(0.01)


def test_eight_samples_per_frame_is_fine():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert wfdb.frame_rate([800, 1000]) == 200.0
        assert wfdb.frame_rate([8, 9]) == 1.0


@pytest.mark.parametrize(
    "rates", [[], [0], [-250], [float("nan")], [float("inf")], ["250"], [True]]
)
def test_invalid_frequencies(rates):
    with pytest.raises(ValueError):
        wfdb.frame_rate(rates)


def test_result_works_with_the_writer(tmp_path):
    """Every frequency is a whole multiple of the frame rate it gives."""
    rates = [500, 250, 62.5]
    fs = wfdb.frame_rate(rates)
    with wfdb.SegmentedRecordWriter(tmp_path / "rec", fs=fs, formats="16") as writer:
        writer.add(
            [np.zeros(int(rate * 4)) for rate in rates],
            start=datetime.datetime(2020, 1, 1),
            signal_fs=rates,
            channel_names=["ECG", "ABP", "Pleth"],
            units=["mV", "mmHg", "NU"],
        )
    header = wfdb.read_header(tmp_path / "rec")
    assert header.fs == 62.5
    assert header.n_frames == 250
