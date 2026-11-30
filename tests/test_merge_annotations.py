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
