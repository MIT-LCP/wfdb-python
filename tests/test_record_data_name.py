"""Public class name and compatibility aliases for selected signal reads."""

import pickle
import warnings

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
    assert not hasattr(wfdb, "read_signals")
    assert not hasattr(wfdb.io, "read_signals")
    assert not hasattr(record_module, "read_signals")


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
