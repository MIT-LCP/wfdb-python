"""Fixed write-model feature and default behavior from wfdb 5.17.0."""

import numpy as np
import pytest

import wfdb
from wfdb.io import _header, _signal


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
