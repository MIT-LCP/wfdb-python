"""Tests for stable signal header validation order."""

import pytest

import wfdb
from wfdb.io._header import SIGNAL_SPECS


def test_multiple_invalid_adc_fields_follow_specification_order(tmp_path):
    """The first invalid ADC field is stable across Python hash seeds."""
    record = wfdb.rdrecord("sample-data/100", sampto=4, physical=False)
    record.adc_res = ["invalid", "invalid"]
    record.adc_zero = ["invalid", "invalid"]

    selected = record._get_write_subset("signal")
    assert list(selected) == [
        field for field in SIGNAL_SPECS.index if field in selected
    ]
    assert list(selected).index("adc_res") < list(selected).index("adc_zero")

    with pytest.raises(TypeError, match="adc_res"):
        record._write_checked_header(str(tmp_path), False, None)
    assert not (tmp_path / "100.hea").exists()
