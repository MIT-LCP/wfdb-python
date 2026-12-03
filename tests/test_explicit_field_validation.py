"""Writer field checks use the same rules without borrowing Record methods."""

import pytest

import wfdb
from wfdb.io.record import _WriteModel


def test_write_model_owns_field_validator():
    """The model defines its own validator rather than binding Record's."""
    assert "check_field" in vars(_WriteModel)
    assert _WriteModel.check_field is not wfdb.Record.check_field


def test_legacy_check_field_still_checks_current_attributes():
    """The public method continues to use the Record's current values."""
    record = wfdb.Record(fs=125)
    record.check_field("fs")
    record.fs = -1
    with pytest.raises(ValueError, match="fs must be a positive number"):
        record.check_field("fs")
