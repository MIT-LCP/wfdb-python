"""Tests for merging annotation objects without file path parsing."""

import numpy as np
import pandas as pd
import pytest

import wfdb


def test_merge_range_order_defaults_and_source_unchanged():
    """Merge keeps ties stable and fills absent optional fields."""
    first = wfdb.Annotation(
        record_name="record",
        extension="atr",
        sample=np.array([1, 5, 5, 8]),
        symbol=["N", "V", "N", "V"],
        chan=np.array([1, 2, 3, 4]),
        fs=250,
    )
    second = wfdb.Annotation(
        record_name="record",
        extension="qrs",
        sample=np.array([2, 5, 7, 8]),
        symbol=["V", "N", "V", "N"],
        aux_note=["a", "b", "c", "d"],
        fs=250,
    )

    result = wfdb.merge_annotations(first, second, start=2, stop=8)

    assert result is not first and result is not second
    assert result.record_name == "record"
    assert result.extension == "atr"
    assert result.fs == 250
    np.testing.assert_array_equal(result.sample, [2, 5, 5, 5, 7])
    assert result.symbol == ["V", "V", "N", "N", "V"]
    np.testing.assert_array_equal(result.chan, [0, 2, 3, 0, 0])
    assert result.aux_note == ["a", "", "", "b", "c"]
    np.testing.assert_array_equal(first.sample, [1, 5, 5, 8])
    assert first.symbol == ["N", "V", "N", "V"]
    assert second.aux_note == ["a", "b", "c", "d"]


def test_merge_read_annotations_can_be_written(tmp_path):
    """The result of combining two reads round trips through the writer."""
    first = wfdb.read_annotations("sample-data/100.atr", stop=2000)
    second = wfdb.read_annotations("sample-data/100.atr", start=2000, stop=4000)

    result = wfdb.io.merge_annotations(first, second)
    output = tmp_path / "combined.atr"
    result.write(output)
    reread = wfdb.read_annotations(output)

    np.testing.assert_array_equal(
        reread.sample, np.concatenate([first.sample, second.sample])
    )
    assert reread.symbol == first.symbol + second.symbol
    assert reread.fs == first.fs


def test_empty_merge_can_be_written_and_read(tmp_path):
    """A range without events is still a writable annotation result."""
    first = wfdb.Annotation("source", "atr", np.array([10]), symbol=["N"], fs=250)
    second = wfdb.Annotation("source", "atr", np.array([20]), symbol=["V"], fs=250)
    merged = wfdb.merge_annotations(first, second, start=30)

    output = tmp_path / "empty.atr"
    merged.write(output)
    reread = wfdb.read_annotations(output)

    assert merged.sample.size == reread.sample.size == 0
    assert reread.symbol == []
    assert reread.fs == 250
    assert first.sample.tolist() == [10]
    assert second.sample.tolist() == [20]


def test_merge_unknown_labels_remains_lossless(tmp_path):
    """Unknown labels keep their raw code and missing symbol for writing."""
    source = wfdb.read_annotations("sample-data/12726.wabp")
    assert any(pd.isna(symbol) for symbol in source.symbol)

    merged = wfdb.merge_annotations(source, source, stop=3000)
    assert any(pd.isna(symbol) for symbol in merged.symbol)
    output = tmp_path / "combined.wabp"
    merged.write(output)
    reread = wfdb.read_annotations(output, label_fields="label_store")

    expected = source.sample < 3000
    np.testing.assert_array_equal(reread.sample, np.repeat(source.sample[expected], 2))
    np.testing.assert_array_equal(
        reread.label_store, np.repeat(source.label_store[expected], 2)
    )


def test_merge_two_ranges_with_different_label_fields(tmp_path):
    """An unknown code in one range does not block merging another range."""
    first = wfdb.read_annotations("sample-data/12726.wabp", stop=2304)
    second = wfdb.read_annotations("sample-data/12726.wabp", start=2304)
    assert first.label_store is None
    assert second.label_store is not None

    result = wfdb.merge_annotations(first, second)
    output = tmp_path / "combined.wabp"
    result.write(output)
    reread = wfdb.read_annotations(output, label_fields="label_store")
    original = wfdb.read_annotations(
        "sample-data/12726.wabp", label_fields="label_store"
    )

    np.testing.assert_array_equal(result.sample, original.sample)
    np.testing.assert_array_equal(result.label_store, original.label_store)
    np.testing.assert_array_equal(reread.label_store, original.label_store)
    assert first.label_store is None


def test_merge_preserves_matching_custom_labels_without_sharing_them():
    """The merged object owns its custom-label definitions."""
    labels = [(42, "X", "Custom event")]
    first = wfdb.Annotation(
        "x", "atr", np.array([1]), symbol=["X"], custom_labels=labels
    )
    second = wfdb.Annotation(
        "x", "qrs", np.array([2]), symbol=["X"], custom_labels=labels.copy()
    )

    merged = wfdb.merge_annotations(first, second)

    assert merged.custom_labels == labels
    assert merged.custom_labels is not first.custom_labels


def test_merge_custom_labels_in_list_and_table_forms(tmp_path):
    """Equivalent definitions compare equally after a write and read."""
    source = wfdb.Annotation(
        "x",
        "atr",
        np.array([1]),
        symbol=["X"],
        custom_labels=[(42, "X", "Custom event")],
    )
    source.write(tmp_path / "x.atr")
    reread = wfdb.read_annotations(tmp_path / "x.atr")
    assert isinstance(reread.custom_labels, pd.DataFrame)

    merged = wfdb.merge_annotations(source, reread)

    np.testing.assert_array_equal(merged.sample, [1, 1])
    assert merged.symbol == ["X", "X"]
    assert source.custom_labels == [(42, "X", "Custom event")]


def test_merge_derives_missing_custom_label_code():
    """A known custom symbol maps to its code when one input lacks codes."""
    labels = [(42, "X", "Custom event")]
    first = wfdb.Annotation(
        "x", "atr", np.array([1]), symbol=["X"], custom_labels=labels
    )
    second = wfdb.Annotation(
        "x",
        "qrs",
        np.array([2]),
        symbol=["X"],
        label_store=np.array([42]),
        custom_labels=labels.copy(),
    )

    result = wfdb.merge_annotations(first, second)

    np.testing.assert_array_equal(result.label_store, [42, 42])
    assert first.label_store is None


def test_custom_symbol_takes_priority_over_standard_symbol():
    """An overriding custom symbol produces the code it defines in memory."""
    labels = [(1, "Q", "Override")]
    first = wfdb.Annotation(
        "x", "atr", np.array([1]), symbol=["Q"], custom_labels=labels
    )
    second = wfdb.Annotation(
        "x",
        "qrs",
        np.array([2]),
        symbol=["Q"],
        label_store=np.array([1]),
        custom_labels=labels.copy(),
    )

    result = wfdb.merge_annotations(first, second)

    np.testing.assert_array_equal(result.label_store, [1, 1])


@pytest.mark.parametrize(
    ("first_changes", "second_changes", "error"),
    [
        ({"record_name": "other"}, {}, "record_name"),
        ({"fs": 100}, {"fs": 200}, "fs"),
        ({}, {"symbol": None, "label_store": np.array([1])}, "label fields"),
        ({"custom_labels": [(42, "X", "First")]}, {}, "custom labels"),
        ({"symbol": ["N", "V"]}, {}, "symbol"),
    ],
)
def test_merge_rejects_incompatible_annotations(first_changes, second_changes, error):
    """Incompatible metadata or malformed fields fail explicitly."""
    params = dict(record_name="x", extension="atr", sample=np.array([1]), symbol=["N"])
    first = wfdb.Annotation(**(params | first_changes))
    second = wfdb.Annotation(**(params | second_changes))

    with pytest.raises(ValueError, match=error):
        wfdb.merge_annotations(first, second)


def test_merge_requires_objects_and_valid_range():
    """The new interface does not interpret annotation file paths."""
    source = wfdb.Annotation("x", "atr", np.array([1]), symbol=["N"])

    with pytest.raises(TypeError, match="Annotation objects"):
        wfdb.merge_annotations("x.atr", source)
    with pytest.raises(ValueError, match="stop must be greater than start"):
        wfdb.merge_annotations(source, source, start=5, stop=5)
