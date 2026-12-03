"""Fixed write-model feature and default behavior from wfdb 5.17.0."""

import numpy as np
import pytest

import wfdb
from wfdb.io import _header, _signal


@pytest.mark.parametrize("expanded", [False, True])
def test_public_digital_features_keep_5_17_0_values(expanded):
    """The public setter retains frame counts, first values, and checksums."""
    if expanded:
        values = [np.array([1, 2, 3, 4]), np.array([-2, 4])]
        signals = {"e_d_signal": values, "samps_per_frame": [2, 1]}
        expected = (2, 2, [1, -2], [10, 2])
    else:
        values = np.array([[1, -2], [3, 4]])
        signals = {"d_signal": values}
        expected = (2, 2, [1, -2], [4, 2])

    record = wfdb.Record(n_sig=2, **signals)
    record.set_d_features(expanded=expanded)

    assert (record.sig_len, record.n_sig, record.init_value, record.checksum) == (
        expected
    )
    assert (
        _signal._digital_feature_values(
            values, signals.get("samps_per_frame"), expanded=expanded
        )
        == expected
    )


@pytest.mark.parametrize("expanded", [False, True])
def test_failed_public_digital_features_leave_counts_unchanged(expanded):
    """An empty array does not leave the Record's counts half-updated."""
    signals = (
        {"e_d_signal": [np.array([], dtype=np.int16)], "samps_per_frame": [1]}
        if expanded
        else {"d_signal": np.empty((0, 1), dtype=np.int16)}
    )
    record = wfdb.Record(n_sig=1, sig_len=7, **signals)

    with pytest.raises(IndexError):
        record.set_d_features(expanded=expanded)

    assert record.n_sig == 1
    assert record.sig_len == 7
    assert record.init_value is None
    assert record.checksum is None


def test_model_prepares_digital_features_and_defaults(tmp_path, monkeypatch):
    """Modern writes use model preparation and retain 5.17.0 header values."""

    def unexpected_legacy_setup(*_args, **_kwargs):
        pytest.fail("called legacy Record feature or default setup")

    monkeypatch.setattr(_signal.SignalMixin, "set_d_features", unexpected_legacy_setup)
    monkeypatch.setattr(_header.HeaderMixin, "set_defaults", unexpected_legacy_setup)

    record = wfdb.Record(
        record_name="source",
        n_sig=1,
        fs=125,
        sig_len=3,
        sig_name=["I"],
        units=["mV"],
        fmt=["16"],
        adc_gain=[200.0],
        baseline=[0],
        d_signal=np.array([[1], [2], [3]], dtype=np.int16),
    )
    wfdb.write_record(tmp_path / "copy", record)

    header = wfdb.rdheader(str(tmp_path / "copy"))
    assert header.adc_res == [16]
    assert header.adc_zero == [0]
    assert header.samps_per_frame == [1]
    assert header.block_size == [0]
    assert header.init_value == [1]
    assert header.checksum == [6]

    wfdb.write_signals(
        tmp_path / "physical",
        np.array([[0.0], [0.1], [0.2]]),
        fs=125,
        kind="physical",
        formats="16",
        channel_names=["I"],
        units=["mV"],
    )
