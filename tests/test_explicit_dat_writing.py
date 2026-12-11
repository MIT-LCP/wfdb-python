"""Modern signal file writes use explicit arrays and channel fields."""

import numpy as np
import pytest

import wfdb
from wfdb.io import _header, _signal
from wfdb.io.record import BaseRecord, _WriteModel


def test_write_model_does_not_inherit_record_encoder_mixins():
    """The private model does not regain the legacy writer methods."""
    for legacy_base in (BaseRecord, _header.HeaderMixin, _signal.SignalMixin):
        assert not issubclass(_WriteModel, legacy_base)


def test_modern_dat_write_does_not_call_signal_mixin(tmp_path, monkeypatch):
    """The model writes .dat files without inherited signal methods."""

    def unexpected_call(*_args, **_kwargs):
        pytest.fail("called an inherited .dat writer")

    monkeypatch.setattr(_signal.SignalMixin, "_wr_dats", unexpected_call)
    monkeypatch.setattr(_signal.SignalMixin, "_check_sig_cohesion", unexpected_call)
    monkeypatch.setattr(_signal.SignalMixin, "_wr_dat_files", unexpected_call)
    wfdb.write_signals(
        tmp_path / "copy",
        np.array([[0.0], [0.1], [0.2]]),
        fs=125,
        kind="physical",
        formats="16",
        channel_names=["I"],
        units=["mV"],
    )

    assert (tmp_path / "copy.dat").exists()
