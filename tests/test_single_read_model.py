"""Check direct single-segment decoding and lazy Record projection."""

import copy
import hashlib
import pickle

import numpy as np
import pytest

import wfdb
from wfdb.io import _signal
from wfdb.io import record as record_module


def _assert_values_equal(new, old):
    new_values = new.signals.values
    old_values = old.signals.values
    new_arrays = new_values if isinstance(new_values, tuple) else (new_values,)
    old_arrays = old_values if isinstance(old_values, tuple) else (old_values,)
    assert len(new_arrays) == len(old_arrays)
    for actual, expected in zip(new_arrays, old_arrays):
        assert actual.dtype == expected.dtype
        np.testing.assert_array_equal(actual, expected)
        np.testing.assert_array_equal(
            np.ma.getmaskarray(actual), np.ma.getmaskarray(expected)
        )


def test_direct_read_needs_no_record_adapter(monkeypatch):
    """A normal single-segment read does not instantiate Record."""

    def fail(*_args, **_kwargs):
        raise AssertionError("Record adapter created during read")

    monkeypatch.setattr(record_module, "_record_from_header_fields", fail)
    read = wfdb.read_signals(
        "sample-data/100", kind="digital", layout="expanded", stop=8
    )
    assert len(read.signals.values) == 2
    assert read.source_header.n_frames == 650000


@pytest.mark.parametrize(
    ("header", "message"),
    [
        ("empty 0 125 0\n", "stop must be greater than start"),
        ("empty 0 125\n", "stop must be greater than start"),
        (
            "empty 1 125 0\nempty.dat 16 200/mV 0 0 0 0 0 I\n",
            "stop must be greater than start",
        ),
        (
            "empty 1 125\nempty.dat 16 200/mV 0 0 0 0 0 I\n",
            "stop must be greater than start",
        ),
        ("empty 0 125 5\n", "No signal values were returned"),
    ],
)
@pytest.mark.parametrize("kind", ["physical", "digital"])
@pytest.mark.parametrize("layout", ["uniform", "expanded"])
def test_zero_length_read_needs_no_record_adapter(
    tmp_path, monkeypatch, header, message, kind, layout
):
    """A header without readable channels raises without making a Record."""
    (tmp_path / "empty.hea").write_text(header)
    (tmp_path / "empty.dat").write_bytes(b"")

    def fail(*_args, **_kwargs):
        raise AssertionError("Record adapter created during read")

    monkeypatch.setattr(record_module, "_record_from_header_fields", fail)
    with pytest.raises(ValueError, match=message):
        wfdb.read_signals(tmp_path / "empty", kind=kind, layout=layout)


@pytest.mark.parametrize("header", ["empty 0 125 0\n", "empty 0 125 5\n"])
@pytest.mark.parametrize("kind", ["physical", "digital"])
@pytest.mark.parametrize("layout", ["uniform", "expanded"])
def test_no_signal_header_named_channel_error(tmp_path, header, kind, layout):
    """A named selection reports the empty set of available channels."""
    (tmp_path / "empty.hea").write_text(header)
    with pytest.raises(
        ValueError,
        match=r"Unknown channel name\(s\): \['I'\]; available channel names: \[\]",
    ):
        wfdb.read_signals(
            tmp_path / "empty", kind=kind, layout=layout, channel_names=["I"]
        )


@pytest.mark.parametrize("kind", ["physical", "digital"])
@pytest.mark.parametrize("layout", ["uniform", "expanded"])
def test_no_signal_header_ignored_channel_error(tmp_path, kind, layout):
    """Ignoring a missing name still reports that no channel was selected."""
    (tmp_path / "empty.hea").write_text("empty 0 125 5\n")
    with pytest.raises(ValueError, match="None of the requested channel names"):
        wfdb.read_signals(
            tmp_path / "empty",
            kind=kind,
            layout=layout,
            channel_names=["I"],
            missing_channels="ignore",
        )


def test_direct_read_copy_and_pickle_keep_conversion():
    """A copied result can create a Record adapter when conversion needs one."""
    read = wfdb.read_signals(
        "sample-data/100", kind="digital", layout="expanded", stop=8
    )
    expected = read.to_physical()
    for restored in (
        copy.copy(read),
        copy.deepcopy(read),
        pickle.loads(pickle.dumps(read)),
    ):
        _assert_values_equal(restored.to_physical(), expected)


def test_expanded_digital_read_reuses_decoded_arrays(monkeypatch):
    """Wrapping decoded integer channels in masks needs no full data copy."""
    decoded = []
    original = _signal._rd_segment

    def capture(*args, **kwargs):
        arrays = original(*args, **kwargs)
        decoded.extend(arrays)
        return arrays

    monkeypatch.setattr(_signal, "_rd_segment", capture)
    read = wfdb.read_signals(
        "sample-data/100",
        kind="digital",
        layout="expanded",
        resolution=16,
        stop=8,
    )
    assert len(decoded) == len(read.signals.values)
    for source, result in zip(decoded, read.signals.values):
        assert np.shares_memory(source, np.asarray(result))


def test_direct_read_pickle_keeps_source_provenance():
    """Pickling keeps the source header and selection of a direct read."""
    read = wfdb.read_signals(
        "sample-data/100", kind="digital", layout="uniform", start=5, stop=8
    )
    restored = pickle.loads(pickle.dumps(read))
    assert restored.source_header == read.source_header
    assert restored.source_signal_header == read.source_signal_header
    assert restored.source_selection == read.source_selection
    assert restored.source_selection.start == 5


@pytest.mark.parametrize("layout", ["uniform", "expanded"])
def test_masked_sample_without_format_marker(tmp_path, layout):
    """A masked format 8 sample has no marker but still converts and validates."""
    read = wfdb.read_signals(
        "sample-data/binformats", kind="digital", layout=layout, channels=[0]
    )
    values = read.signals.values
    if layout == "uniform":
        values[2, 0] = np.ma.masked
    else:
        values[0][2] = np.ma.masked

    converted = read.to_digital()
    converted_values = converted.signals.values
    if layout == "expanded":
        converted_values = converted_values[0]
    else:
        converted_values = converted_values[:, 0]
    assert converted_values.mask[2]

    with pytest.raises(ValueError, match="format 80's valid range"):
        read.write(tmp_path / "out", formats="80")


@pytest.mark.parametrize(
    ("source", "header", "dat_sha256"),
    [
        (
            "sample-data/03700181",
            "copy 3 125 75000 17:27:45 15/08/1994\n"
            "copy.dat 212x4 2963.77(0)/mV 12 0 67 -11266 0 MCL1\n"
            "copy.dat 212x1 12.84(-1605)/mmHg 12 0 -943 -23651 0 ABP\n"
            "copy.dat 212x1 2000.0(0)/mV 12 0 -208 -813 0 RESP\n",
            "1d59e406d10292a0f9a913f7a21399fa24c960617982a7f4ea53303994947a00",
        ),
        (
            "sample-data/n8_evoked_raw_95_F1_R9",
            "copy 2 48000 2022144\n"
            "copy.dat 24x1 2.4011e-11(0)/nV 24 0 -793009 -8557\n"
            "copy.dat 24x1 6.8094e-14(0)/V 24 0 -357156 -18696\n"
            "# #<SPL>: 95 <Stim Freq (kHz)>: 1 <Ear>: r "
            "<Trial Length (samples)>: 2002 <Condition>: Normal\n",
            "60471d87c5945d4b562facb11c5a8d8e708a8b213694f261c1875150f03f86af",
        ),
    ],
)
def test_full_expanded_digital_write_updates_header_but_keeps_data_bytes(
    tmp_path, source, header, dat_sha256
):
    """Full expanded reads update declarations and keep 5.17.0 data bytes."""
    read = wfdb.read_signals(source, kind="digital", layout="expanded")
    read.write(tmp_path / "copy", signal_alignment="aligned")
    assert (tmp_path / "copy.hea").read_bytes() == header.encode()
    assert hashlib.sha256((tmp_path / "copy.dat").read_bytes()).hexdigest() == (
        dat_sha256
    )
