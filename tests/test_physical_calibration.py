"""Regression tests for automatic physical signal calibration."""

import numpy as np
import pytest

import wfdb
from tests._legacy_reader import read_mutable_record


@pytest.mark.parametrize("writer", ["wrsamp", "write_record"])
@pytest.mark.parametrize("layout", ["uniform", "expanded"])
def test_calibration_ignores_missing_samples(tmp_path, writer, layout):
    """Both writers calibrate physical signals with missing samples."""
    if layout == "uniform":
        values = np.array([[0.0], [np.nan], [0.2]])
        signals = {"p_signal": values}
    else:
        values = np.array([0.0, 0.1, np.nan, 0.3, 0.4, 0.5])
        signals = {"e_p_signal": [values], "samps_per_frame": [2]}

    if writer == "wrsamp":
        wfdb.wrsamp(
            "x", fs=100, units=["mV"], sig_name=["I"], write_dir=tmp_path, **signals
        )
    else:
        record = wfdb.Record(
            record_name="x",
            fs=100,
            n_sig=1,
            sig_len=3,
            units=["mV"],
            sig_name=["I"],
            **signals,
        )
        wfdb.write_record(tmp_path / "x", record)
        assert record.fmt is None
        assert record.adc_gain is None

    written = read_mutable_record(tmp_path / "x", layout=layout)
    actual = written.p_signal[:, 0] if layout == "uniform" else written.e_p_signal[0]
    expected = values[:, 0] if layout == "uniform" else values
    np.testing.assert_allclose(actual, expected, atol=0.01, rtol=0, equal_nan=True)
    assert written.fmt is not None
    assert written.adc_gain is not None
    assert written.baseline is not None


@pytest.mark.parametrize("layout", ["uniform", "expanded"])
def test_all_missing_channel_can_be_calibrated(tmp_path, layout):
    """A channel of only NaN values still uses the missing sample marker."""
    if layout == "uniform":
        signals = {"p_signal": np.full((3, 1), np.nan)}
    else:
        signals = {
            "e_p_signal": [np.full(6, np.nan)],
            "samps_per_frame": [2],
        }
    wfdb.wrsamp(
        "x", fs=100, units=["mV"], sig_name=["I"], write_dir=tmp_path, **signals
    )
    written = read_mutable_record(tmp_path / "x", layout=layout)
    actual = written.p_signal if layout == "uniform" else written.e_p_signal[0]
    assert np.isnan(actual).all()


def test_infinite_sample_has_clear_error(tmp_path):
    """Infinity cannot be calibrated automatically."""
    with pytest.raises(ValueError, match="Signal contains inf"):
        wfdb.wrsamp(
            "x",
            fs=100,
            units=["mV"],
            sig_name=["I"],
            p_signal=np.array([[0.0], [np.inf], [0.2]]),
            write_dir=tmp_path,
        )
