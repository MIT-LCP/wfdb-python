"""Writer field checks use the same rules without calling Record methods."""

import numpy as np
import pytest

import wfdb


def test_write_model_validates_without_record_check_field(tmp_path, monkeypatch):
    """A modern write can validate headers without the Record method."""

    def unexpected_check(*_args, **_kwargs):
        pytest.fail("called Record.check_field")

    monkeypatch.setattr(wfdb.Record, "check_field", unexpected_check)
    wfdb.write_signals(
        tmp_path / "valid",
        np.array([[0.0], [0.1], [0.2]]),
        fs=125,
        kind="physical",
        formats="16",
        channel_names=["I"],
        units=["mV"],
    )

    assert (tmp_path / "valid.hea").exists()


def test_legacy_check_field_still_checks_current_attributes():
    """The public method continues to use the Record's current values."""
    record = wfdb.Record(fs=125)
    record.check_field("fs")
    record.fs = -1
    with pytest.raises(ValueError, match="fs must be a positive number"):
        record.check_field("fs")
