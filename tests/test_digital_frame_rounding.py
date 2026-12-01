"""Digital frame smoothing follows WFDB C low-resolution rounding."""

import numpy as np
import pytest

import wfdb


@pytest.mark.parametrize(
    ("samples", "spf", "expected"),
    [
        ([0, 1, -1, 0, 1, 2, -2, -1, -32768, 0], 2, [1, 0, 2, -1, -32768]),
        (
            [0, 0, 1, 0, 0, 2, -1, 0, 0, -2, 0, 0, -32768, 0, 0],
            3,
            [0, 1, 0, -1, -32768],
        ),
    ],
)
def test_smooth_frames_rounds_nearest_with_ties_up(samples, spf, expected):
    """Positive, negative, and invalid samples follow the C rounding rule."""
    record = wfdb.Record(
        e_d_signal=[np.array(samples, dtype=np.int16)],
        samps_per_frame=[spf],
        fmt=["16"],
    )

    np.testing.assert_array_equal(record.smooth_frames("digital")[:, 0], expected)


def test_rdrecord_smooths_digital_frames_like_wfdb_c(tmp_path):
    """The default record reader applies the same rounding to file data."""
    expanded = np.array([0, 1, -1, 0, 1, 2, -2, -1], dtype=np.int16)
    wfdb.wrsamp(
        "rounded",
        fs=250,
        units=["mV"],
        sig_name=["ECG"],
        e_d_signal=[expanded],
        samps_per_frame=[2],
        fmt=["16"],
        adc_gain=[200],
        baseline=[0],
        write_dir=tmp_path,
    )

    path = tmp_path / "rounded"
    raw = wfdb.rdrecord(path, physical=False, smooth_frames=False)
    smoothed = wfdb.rdrecord(path, physical=False)
    physical = wfdb.rdrecord(path)
    selected = wfdb.read_signals(path, kind="digital", layout="uniform")

    np.testing.assert_array_equal(raw.e_d_signal[0], expanded)
    np.testing.assert_array_equal(smoothed.d_signal[:, 0], [1, 0, 2, -1])
    np.testing.assert_array_equal(selected.signals.values[:, 0], [1, 0, 2, -1])
    np.testing.assert_allclose(physical.p_signal[:, 0], [0.005, 0, 0.01, -0.005])


def test_smooth_frames_does_not_overflow_a_large_integer_mean():
    """Rounding the quotient works even when sum plus half would overflow."""
    largest = np.iinfo(np.int64).max
    record = wfdb.Record(
        e_d_signal=[np.array([largest, 0], dtype=np.int64)],
        samps_per_frame=[2],
        fmt=[None],
    )

    assert record.smooth_frames("digital")[0, 0] == largest // 2 + 1
