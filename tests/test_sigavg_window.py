"""The window of offsets that sigavg averages over."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

import wfdb
from wfdb import processing


def write_record(tmp_path, name, fs, n_samples, sample):
    wfdb.write_signals(
        tmp_path / name,
        np.arange(n_samples, dtype=np.int64).reshape(-1, 1),
        fs=fs,
        kind="digital",
        formats="16",
        channel_names=["ECG"],
        units=["mV"],
        adc_gain=[1],
        baseline=[0],
        missing="none",
    )
    annotation = wfdb.Annotation(name, "atr", np.array([sample]), symbol=["N"], fs=fs)
    wfdb.write_annotations(tmp_path / f"{name}.atr", annotation)
    return str(tmp_path / name)


@pytest.mark.parametrize(
    ("fs", "start_range", "stop_range", "first", "last"),
    [
        # Where a window edge falls on a whole sample, building the window
        # from floating-point times gave an extra offset at the end.
        (360, -0.05, 0.05, -18, 17),
        (500, -0.1, 0.1, -50, 49),
        (128, -0.04, 0.04, -5, 4),
        # Where it does not, the window was already right.
        (250, -0.05, 0.05, -12, 12),
        (10, -0.2, 0.2, -2, 1),
    ],
)
def test_window_offsets_are_whole_samples(
    tmp_path, fs, start_range, stop_range, first, last
):
    """Each end is rounded to the nearest sample, and the last is excluded."""
    record = write_record(tmp_path, "window", fs, 4 * fs, 2 * fs)

    result = processing.sigavg(
        record,
        "atr",
        return_df=True,
        start_range=start_range,
        stop_range=stop_range,
    )

    expected = np.arange(first, last + 1) / fs
    assert len(result) == last - first + 1
    assert_allclose(result["Time"], np.around(expected, decimals=5), atol=1e-9)


def test_default_window_at_360_hz(tmp_path):
    """The default window is 36 offsets at 360 Hz, not 37."""
    record = write_record(tmp_path, "default", 360, 1440, 720)

    result = processing.sigavg(record, "atr", return_df=True)

    assert len(result) == 36
    assert result["Time"].iloc[0] == pytest.approx(-18 / 360, abs=1e-5)
    assert result["Time"].iloc[-1] == pytest.approx(17 / 360, abs=1e-5)


def test_window_shorter_than_one_sample(tmp_path):
    """A window that rounds to no samples is reported, not returned empty."""
    record = write_record(tmp_path, "narrow", 10, 40, 20)

    with pytest.raises(Exception, match="shorter than one sample"):
        processing.sigavg(
            record,
            "atr",
            return_df=True,
            start_range=-0.001,
            stop_range=0.001,
        )


def test_window_does_not_depend_on_how_the_edge_is_written(tmp_path):
    """The same edge given as a fraction or a decimal gives the same window."""
    record = write_record(tmp_path, "edge", 360, 1440, 720)

    as_decimal = processing.sigavg(
        record, "atr", return_df=True, start_range=-0.05, stop_range=0.05
    )
    as_fraction = processing.sigavg(
        record, "atr", return_df=True, start_range=-18 / 360, stop_range=18 / 360
    )

    assert len(as_decimal) == len(as_fraction)
    assert_allclose(as_decimal["Time"], as_fraction["Time"])
