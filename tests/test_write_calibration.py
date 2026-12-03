"""Fixed calibration expectations from the pre-refactor Record writer."""

import numpy as np
import pytest

import wfdb
from wfdb.io import _signal
from wfdb.io.record import Record, _write_adc_params, _WriteModel


@pytest.mark.parametrize(
    ("samples", "fmt", "gain", "baseline"),
    [
        ([np.nan, np.nan], "16", 1, 1),
        ([0.0, 0.0], "16", 1, 1),
        ([2.0, 2.0], "16", 0.5, 0),
        ([-1.0, 0.0, 2.0], "16", 21844.0, -10923),
        ([1.0, 2.0], "16", 65534.0, -98301),
        ([-2.0, -1.0], "212", 4094.0, 6141),
        ([1e9, 1e9 + 1], "16", 2.1475164128524837, -(2**31)),
    ],
)
def test_uniform_calibration_matches_5_17_0(samples, fmt, gain, baseline):
    """The model keeps 5.17.0 calibration for common and boundary cases."""
    values = np.asarray(samples, dtype=float)[:, np.newaxis]
    gains, baselines = _write_adc_params(values, [fmt], expanded=False)
    assert gains == pytest.approx([gain])
    assert baselines == [baseline]


def test_expanded_calibration_matches_5_17_0():
    """Each expanded channel uses its own format and value range."""
    values = (np.array([-1.0, 0.0, 2.0]), np.array([-2.0, -1.0]))
    gains, baselines = _write_adc_params(values, ["16", "212"], expanded=True)
    assert gains == pytest.approx([21844.0, 4094.0])
    assert baselines == [-10923, 6141]


@pytest.mark.parametrize("expanded", [False, True])
def test_calibration_rejects_infinity(expanded):
    """Infinite physical samples cannot be calibrated."""
    values = (np.array([1.0, np.inf]),) if expanded else np.array([[1.0], [np.inf]])
    with pytest.raises(ValueError, match="Signal contains inf"):
        _write_adc_params(values, ["16"], expanded=expanded)


def test_model_prepares_calibration_before_feature_setup(tmp_path, monkeypatch):
    """Feature setup sees calculated formats, gains, and baselines."""
    original = _signal.SignalMixin.set_d_features
    checked_writes = []

    def check_prepared(self, *args, **kwargs):
        if isinstance(self, _WriteModel) and kwargs.get("do_adc"):
            assert self.fmt is not None
            assert self.adc_gain is not None
            assert self.baseline is not None
            checked_writes.append(self.record_name)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(_signal.SignalMixin, "set_d_features", check_prepared)
    values = np.array([[0.0], [0.1], [0.2]])
    wfdb.write_signals(
        tmp_path / "arrays",
        values,
        fs=125,
        kind="physical",
        formats="16",
        channel_names=["I"],
        units=["mV"],
    )
    record = Record(
        record_name="record",
        fs=125,
        n_sig=1,
        sig_len=3,
        sig_name=["I"],
        units=["mV"],
        p_signal=values,
    )
    wfdb.write_record(tmp_path / "record", record)
    assert checked_writes == ["arrays", "record"]
