"""Separate current storage declarations from logical and source metadata."""

import pickle
from dataclasses import FrozenInstanceError

import pytest

import wfdb
from tests._legacy_reader import read_mutable_record
from wfdb.io import _header


def _storage(record):
    """Capture current per-channel storage fields without caching them."""
    return _header._capture_signal_fields(record, _header.SIGNAL_SPECS.index).storage


def test_selected_record_storage_keeps_source_skew_separate():
    """Current declarations and source header stay separate after selection."""
    record = read_mutable_record(
        "sample-data/100skew", layout="uniform", stop=8, channels=[1], kind="digital"
    )
    storage = _storage(record)

    assert storage[0].file_name == "100.dat"
    assert storage[0].fmt == "212"
    assert storage[0].skew == 3
    assert record.source_header.signals[1].skew == 3
    assert isinstance(hash(storage), int)
    assert pickle.loads(pickle.dumps(storage)) == storage
    with pytest.raises(FrozenInstanceError):
        storage[0].file_name = "other.dat"

    record.file_name[0] = "other.dat"
    record.skew[0] = 1
    assert storage[0].file_name == "100.dat"
    assert _storage(record)[0].file_name == "other.dat"
    assert _storage(record)[0].skew == 1
    assert record.source_header.signals[1].file_name == "100.dat"


def test_manual_record_has_current_storage_without_a_source():
    """Storage fields come from the Record even when no file was read."""
    record = wfdb.Record(
        n_sig=1,
        sig_name=["I"],
        file_name=["manual.dat"],
        fmt=["16"],
        samps_per_frame=[2],
        byte_offset=[0],
    )

    assert record.source_header is None
    assert record.metadata.signals[0].name == "I"
    storage = _storage(record)
    assert storage[0].file_name == "manual.dat"
    assert storage[0].fmt == "16"
    assert storage[0].samps_per_frame == 2
    assert storage[0].byte_offset == 0


def test_partial_storage_edit_does_not_hide_logical_metadata():
    """A storage mismatch does not make the logical snapshot unusable."""
    record = wfdb.Record(n_sig=2, sig_name=["I", "II"], file_name=["a.dat"])

    assert [signal.name for signal in record.metadata.signals] == ["I", "II"]
    with pytest.raises(ValueError, match="file_name must have 2 channel entries"):
        _storage(record)

    record.file_name.append("b.dat")
    assert [channel.file_name for channel in _storage(record)] == [
        "a.dat",
        "b.dat",
    ]


def test_invalid_skew_does_not_break_logical_metadata():
    """An invalid storage field cannot make Record.metadata raise."""
    record = wfdb.Record(n_sig=1, sig_name=["I"], skew=1)

    assert record.metadata.signals[0].name == "I"


def test_variable_layout_storage_keeps_null_signal_fields():
    """Layout channels can describe storage without loaded samples."""
    selected = read_mutable_record(
        "sample-data/multi-segment/p000878/p000878-2137-10-26-16-57",
        layout="uniform",
        stop=100,
        channels=[1, 0],
        kind="digital",
        combine_segments=False,
    )
    layout = selected.segments[0]

    assert [(channel.file_name, channel.fmt) for channel in _storage(layout)] == [
        ("~", "0"),
        ("~", "0"),
    ]
    assert [signal.name for signal in layout.metadata.signals] == ["II", "PLETH"]
