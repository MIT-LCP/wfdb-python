"""The write model derives defaults without inherited header helpers."""

import numpy as np
import pytest

import wfdb
from wfdb.io import _header
from wfdb.io.record import _WriteModel


def test_write_model_prepares_defaults_without_header_helpers(monkeypatch):
    """The model uses field values and a snapshot for its defaults."""
    record = wfdb.Record(
        record_name="copy",
        fs=125,
        n_sig=1,
        sig_len=3,
        p_signal=np.array([[0.0], [0.1], [0.2]]),
        fmt=["16"],
        adc_gain=[200.0],
        baseline=[0],
        units=["mV"],
        sig_name=["I"],
    )
    model = _WriteModel.from_record(record, "p_signal", "uniform", None)
    model.record_name = "copy"

    def unexpected_helper(*_args, **_kwargs):
        pytest.fail("called an inherited header helper")

    monkeypatch.setattr(_header.HeaderMixin, "get_write_fields", unexpected_helper)
    monkeypatch.setattr(
        _header.HeaderMixin, "_auto_signal_file_names", unexpected_helper
    )
    model._prepare_defaults()

    assert model.file_name == ["copy.dat"]


def test_write_model_owns_overwrite_warning():
    """The model no longer binds the Record warning method."""
    assert _WriteModel._warn_about_replacing_other_files is not (
        wfdb.Record._warn_about_replacing_other_files
    )
