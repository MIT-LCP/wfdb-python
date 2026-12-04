"""Modern writers do not use public Record methods as adapters."""

import numpy as np

import wfdb
from tests._legacy_reader import read_mutable_record
from wfdb.io import record as record_module


def test_modern_write_does_not_call_record_checksum_method(tmp_path, monkeypatch):
    """Checksum calculation uses explicit digital arrays."""
    source = read_mutable_record(
        "sample-data/100", stop=8, kind="digital", layout="uniform"
    )

    def fail_if_called(*_args, **_kwargs):
        raise AssertionError("Record.calc_checksum was called")

    monkeypatch.setattr(wfdb.Record, "calc_checksum", fail_if_called)
    wfdb.write_record(tmp_path / "copy", source)
    assert (tmp_path / "copy.hea").exists()


def test_write_record_does_not_create_a_record_adapter(tmp_path, monkeypatch):
    """write_record converts current fields at the private write boundary."""
    source = read_mutable_record(
        "sample-data/100", stop=8, kind="digital", layout="uniform"
    )

    def fail_if_called(*_args, **_kwargs):
        raise AssertionError("legacy Record write adapter was called")

    monkeypatch.setattr(record_module, "_prepare_record_for_write", fail_if_called)
    monkeypatch.setattr(wfdb.Record, "wrsamp", fail_if_called)
    wfdb.write_record(tmp_path / "copy", source)
    assert (tmp_path / "copy.hea").exists()


def test_signal_read_write_does_not_call_record_writer(tmp_path, monkeypatch):
    """RecordData writes selected values through private state."""
    source = wfdb.read_record(
        "sample-data/100", stop=8, kind="digital", layout="uniform"
    )

    def fail_if_called(*_args, **_kwargs):
        raise AssertionError("Record.wrsamp was called")

    monkeypatch.setattr(wfdb.Record, "wrsamp", fail_if_called)
    source.write(tmp_path / "copy")
    assert (tmp_path / "copy.hea").exists()


def test_write_signals_does_not_construct_a_record(tmp_path, monkeypatch):
    """The array writer creates private write state directly."""

    def fail_if_called(*_args, **_kwargs):
        raise AssertionError("Record constructor was called")

    monkeypatch.setattr(record_module, "Record", fail_if_called)
    wfdb.write_signals(
        tmp_path / "copy",
        np.array([[1], [2], [3]], dtype=np.int16),
        fs=125,
        kind="digital",
        formats="16",
        channel_names=["I"],
        units=["mV"],
        adc_gain=[200.0],
        baseline=[0],
        missing="none",
    )
    assert (tmp_path / "copy.hea").exists()
