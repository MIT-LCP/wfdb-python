"""Compare direct single-segment reads with the temporary Record path."""

import copy
import pickle

import numpy as np
import pytest

import wfdb
from wfdb.io import _signal, signal_values
from wfdb.io import record as record_module

CASES = [
    ("sample-data/100", {"stop": 8}),
    ("sample-data/mixedsignals", {"start": 10, "stop": 20, "channels": [3, 0]}),
    (
        "sample-data/100skew",
        {"start": 10, "stop": 20, "signal_alignment": "raw"},
    ),
    (
        "sample-data/100",
        {
            "stop": 8,
            "channel_names": ["V5", "__missing__"],
            "missing_channels": "ignore",
        },
    ),
    ("sample-data/n8_evoked_raw_95_F1_R9", {"stop": 8}),
]


def _old_view(path, kind, layout, options):
    """Build the pre-refactor view through the still-public Record reader."""
    record = wfdb.read_record(path, kind=kind, layout=layout, **options)
    mask = (
        record_module._digital_missing_mask(record, layout == "expanded")
        if kind == "digital"
        else None
    )
    return signal_values._from_record(record, kind, layout == "expanded", mask=mask)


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


@pytest.mark.parametrize(("path", "options"), CASES)
@pytest.mark.parametrize("kind", ["physical", "digital"])
@pytest.mark.parametrize("layout", ["uniform", "expanded"])
def test_direct_single_read_matches_record_path(path, options, kind, layout):
    """Selection, values, metadata, provenance and conversion stay identical."""
    old = _old_view(path, kind, layout, options)
    new = wfdb.read_signals(path, kind=kind, layout=layout, **options)
    _assert_values_equal(new, old)
    assert new.metadata == old.metadata
    assert new.source_header == old.source_header
    assert new.source_signal_header == old.source_signal_header
    assert new.source_selection == old.source_selection
    assert new.source_segments == old.source_segments
    if kind == "digital":
        _assert_values_equal(new.to_physical(), old.to_physical())
    else:
        _assert_values_equal(new.to_digital(), old.to_digital())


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
