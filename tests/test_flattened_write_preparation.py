"""Flattened write preparation keeps the 5.17.0 format and marker rules."""

import numpy as np
import pytest

import wfdb
from tests._legacy_reader import read_mutable_record
from wfdb.io.record import Record, _flattened_write_fields


def test_mixed_file_formats_recode_missing_markers_without_mutating_values():
    """Channels sharing a file use format 32 and its missing marker."""
    digital = np.array([[-32768, -2048], [1, 2]], dtype=np.int16)
    fields = _flattened_write_fields(
        n_sig=2,
        units=["mV", None],
        formats=["16", "212"],
        file_names=["shared.dat", "shared.dat"],
        gains=[200.0, None],
        baselines=[0, None],
        digital=digital,
        physical=None,
        expanded=False,
    )

    assert fields.units == ["mV", "NU"]
    assert fields.formats == ["32", "32"]
    assert fields.gains == [200.0, 1.0]
    assert fields.baselines == [0, 0]
    assert not fields.needs_calibration
    np.testing.assert_array_equal(fields.digital, [[-(2**31), -(2**31)], [1, 2]])
    np.testing.assert_array_equal(digital, [[-32768, -2048], [1, 2]])


def test_incomplete_physical_fields_request_format_32_calibration():
    """Physical values are calibrated after the target format is selected."""
    fields = _flattened_write_fields(
        n_sig=2,
        units=["mV", "mV"],
        formats=[None, "16"],
        file_names=["a.dat", "b.dat"],
        gains=[None, 200.0],
        baselines=[None, 0],
        digital=None,
        physical=np.array([[0.0, 1.0], [0.1, 1.1]]),
        expanded=False,
    )

    assert fields.formats == ["32", "32"]
    assert fields.needs_calibration


def test_modern_flattened_write_does_not_call_record_preparation(tmp_path, monkeypatch):
    """The model no longer borrows Record's flattened-write method."""

    def unexpected_preparation(*_args, **_kwargs):
        pytest.fail("called Record._prepare_flattened_write")

    monkeypatch.setattr(Record, "_prepare_flattened_write", unexpected_preparation)
    record = read_mutable_record(
        "sample-data/multi-segment/041s/041s",
        kind="digital",
        layout="uniform",
        stop=8,
    )
    wfdb.write_record(tmp_path / "copy", record, signal_alignment="aligned")
    assert (tmp_path / "copy.hea").exists()
