"""ADC conversion from explicit arrays keeps the public Record behavior."""

import numpy as np
import pytest

import wfdb
from wfdb.io import _signal


@pytest.mark.parametrize("expanded", [False, True])
def test_explicit_adc_keeps_missing_markers_and_input_values(expanded):
    """Each channel uses its format marker without changing caller arrays."""
    uniform = np.array([[0.5, -0.5], [np.nan, np.nan]], dtype=np.float32)
    values = [uniform[:, 0].copy(), uniform[:, 1].copy()] if expanded else uniform
    digital = _signal._adc_values(
        values, ["16", "212"], [200.0, 100.0], [0, 0], expanded=expanded
    )

    expected = [[100, -50], [-32768, -2048]]
    actual = np.column_stack(digital) if expanded else digital
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(
        np.column_stack(values) if expanded else values, uniform
    )


def test_public_adc_inplace_retains_record_mutation():
    """Record.adc(inplace=True) still moves values to the digital field."""
    physical = np.array([[0.5], [np.nan]], dtype=np.float64)
    record = wfdb.Record(p_signal=physical, fmt=["16"], adc_gain=[200.0], baseline=[0])

    assert record.adc(inplace=True) is None
    assert record.p_signal is None
    np.testing.assert_array_equal(record.d_signal, [[100], [-32768]])
    np.testing.assert_array_equal(physical, [[100], [-32768]])


def test_model_write_does_not_call_record_adc(tmp_path, monkeypatch):
    """Modern physical writes use the explicit array conversion."""

    def unexpected_adc(*_args, **_kwargs):
        pytest.fail("called SignalMixin.adc")

    monkeypatch.setattr(_signal.SignalMixin, "adc", unexpected_adc)
    wfdb.write_signals(
        tmp_path / "copy",
        np.array([[0.0], [0.1], [0.2]]),
        fs=125,
        kind="physical",
        formats="16",
        channel_names=["I"],
        units=["mV"],
    )
    assert (tmp_path / "copy.hea").exists()
