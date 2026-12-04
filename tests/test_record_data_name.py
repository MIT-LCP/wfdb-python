"""Public class name and compatibility aliases for selected signal reads."""

import pickle
import warnings

import pytest

import wfdb
import wfdb.io
from wfdb.io import record as record_module
from wfdb.io import signal_values


def test_read_record_returns_record_data_without_warning():
    """The result and its representation use the new class name."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        read = wfdb.read_record("sample-data/100", layout="uniform", stop=3)
        assert isinstance(read, wfdb.RecordData)
        assert isinstance(read, wfdb.io.RecordData)
        assert repr(read).startswith("RecordData(")


def test_signal_read_public_aliases_are_removed():
    """Only the historical pickle path retains the old class name."""
    assert not hasattr(wfdb, "SignalRead")
    assert not hasattr(wfdb.io, "SignalRead")
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        pickle_alias = signal_values.SignalRead
    assert pickle_alias is wfdb.RecordData


def test_read_signals_is_removed_from_public_modules():
    """The 6.0 API has one combined selected-record reader."""
    for module, old_name, replacement in (
        (wfdb, "read_signals", "wfdb.read_record"),
        (wfdb.io, "read_signals", "wfdb.io.read_record"),
    ):
        assert not hasattr(module, old_name)
        with pytest.raises(AttributeError, match=replacement):
            getattr(module, old_name)
    assert not hasattr(record_module, "read_signals")


def test_removed_class_aliases_name_record_data():
    """Importing the removed alias gives a useful replacement."""
    for module, old_name, replacement in (
        (wfdb, "SignalRead", "wfdb.RecordData"),
        (wfdb.io, "SignalRead", "wfdb.io.RecordData"),
    ):
        with pytest.raises(AttributeError, match=replacement):
            getattr(module, old_name)


@pytest.mark.parametrize(
    ("old_name", "replacement"),
    [
        ("p_signal", "signals.values"),
        ("d_signal", "signals.values"),
        ("e_p_signal", "signals.values"),
        ("e_d_signal", "signals.values"),
        ("fs", "metadata.fs"),
        ("sig_name", "metadata.signals"),
        ("n_sig", "metadata.n_signals"),
        ("sig_len", "metadata.n_frames"),
        ("units", "metadata.signals"),
        ("adc_gain", "metadata.signals"),
        ("baseline", "metadata.signals"),
        ("fmt", "metadata.channels"),
        ("comments", "metadata.comments"),
        ("base_date", "metadata.base_date"),
        ("base_time", "metadata.base_time"),
        ("wrsamp", "write_record"),
        ("adc", "to_digital"),
        ("dac", "to_physical"),
    ],
)
def test_old_record_fields_name_the_modern_equivalent(old_name, replacement):
    """Old Record attribute access points to the RecordData shape."""
    data = wfdb.read_record("sample-data/100", layout="uniform", stop=3)
    assert not hasattr(data, old_name)
    with pytest.raises(AttributeError, match=replacement):
        getattr(data, old_name)


def test_unrelated_missing_field_has_plain_attribute_error():
    """Unknown names retain ordinary Python attribute behavior."""
    data = wfdb.read_record("sample-data/100", layout="uniform", stop=3)
    with pytest.raises(AttributeError, match="no attribute 'not_a_record_field'"):
        _ = data.not_a_record_field


def test_new_pickle_records_record_data_class_name():
    """New pickles do not depend on the public aliases removed in 6.0."""
    read = wfdb.read_record("sample-data/100", layout="uniform", stop=3)
    payload = pickle.dumps(read, protocol=4)
    assert b"wfdb.io.signal_values" in payload
    assert b"RecordData" in payload
    assert b"SignalRead" not in payload
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        loaded = pickle.loads(payload)
    assert type(loaded) is wfdb.RecordData
    assert loaded.source_header == read.source_header
