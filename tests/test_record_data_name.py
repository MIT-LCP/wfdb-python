"""Public class name and compatibility aliases for selected signal reads."""

import pickle
import warnings

import pytest

import wfdb
import wfdb.io
from wfdb.io import signal_values


def test_read_signals_returns_record_data_without_warning():
    """The result and its representation use the new class name."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        read = wfdb.read_signals("sample-data/100", layout="uniform", stop=3)
        assert isinstance(read, wfdb.RecordData)
        assert isinstance(read, wfdb.io.RecordData)
        assert repr(read).startswith("RecordData(")


def test_signal_read_aliases_refer_to_record_data():
    """Both public import paths warn, while the pickle path stays quiet."""
    with pytest.warns(
        DeprecationWarning,
        match=r"wfdb\.SignalRead is deprecated; use wfdb\.RecordData instead "
        r"\(see the migration guide\)",
    ):
        public_alias = wfdb.SignalRead
    with pytest.warns(
        DeprecationWarning,
        match=r"wfdb\.io\.SignalRead is deprecated; use "
        r"wfdb\.io\.RecordData instead \(see the migration guide\)",
    ):
        io_alias = wfdb.io.SignalRead
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        pickle_alias = signal_values.SignalRead
    assert public_alias is io_alias is pickle_alias is wfdb.RecordData
    read = wfdb.read_signals("sample-data/100", layout="uniform", stop=3)
    assert isinstance(read, public_alias)
    assert isinstance(read, io_alias)


def test_new_pickle_records_record_data_class_name():
    """New pickles do not depend on the public aliases removed in 6.0."""
    read = wfdb.read_signals("sample-data/100", layout="uniform", stop=3)
    payload = pickle.dumps(read, protocol=4)
    assert b"wfdb.io.signal_values" in payload
    assert b"RecordData" in payload
    assert b"SignalRead" not in payload
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        loaded = pickle.loads(payload)
    assert type(loaded) is wfdb.RecordData
    assert loaded.source_header == read.source_header
