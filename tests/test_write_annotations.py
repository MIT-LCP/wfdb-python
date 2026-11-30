"""Tests for writing an Annotation to an explicit filename."""

import pathlib

import fsspec
import numpy as np
import pandas as pd
import pytest

import wfdb


def test_local_round_trip_preserves_source(tmp_path):
    """The new writer uses the filename and leaves the source object alone."""
    source = wfdb.read_annotations("sample-data/100.atr", stop=3600)
    assert source.label_store is None
    path = tmp_path / "copy.atr"

    assert wfdb.write_annotations(path, source) is None

    result = wfdb.read_annotations(path)
    np.testing.assert_array_equal(result.sample, source.sample)
    assert result.symbol == source.symbol
    assert result.fs == source.fs
    assert result.record_name == "copy"
    assert source.record_name == "100"
    assert source.extension == "atr"
    assert source.label_store is None


def test_annotation_write_method_accepts_filename_and_write_fs(tmp_path):
    """The method writes to a new name without changing the source object."""
    source = wfdb.read_annotations("sample-data/100.atr", stop=3600)
    path = tmp_path / "copy.atr"

    assert source.write(path, write_fs=False) is None

    result = wfdb.read_annotations(path)
    np.testing.assert_array_equal(result.sample, source.sample)
    assert result.fs is None
    assert source.fs is not None
    assert source.record_name == "100"
    assert source.extension == "atr"


def test_custom_labels_are_not_changed(tmp_path):
    """Writing from symbols does not replace the caller's custom labels."""
    source = wfdb.Annotation(
        record_name="source",
        extension="atr",
        sample=np.array([10, 20]),
        symbol=["X", "X"],
        custom_labels=[(42, "X", "Custom event")],
        fs=250,
    )
    wfdb.write_annotations(tmp_path / "copy.atr", source)
    result = wfdb.read_annotations(tmp_path / "copy.atr", label_fields="label_store")
    np.testing.assert_array_equal(result.label_store, [42, 42])
    assert source.custom_labels == [(42, "X", "Custom event")]
    assert source.symbol == ["X", "X"]
    assert source.label_store is None


def test_write_fs_can_be_omitted(tmp_path):
    """The optional flag controls whether fs is stored in the file."""
    source = wfdb.read_annotations("sample-data/100.atr", stop=3600)
    path = tmp_path / "without_fs.atr"
    wfdb.write_annotations(path, source, write_fs=False)
    assert wfdb.read_annotations(path).fs is None


def test_empty_annotation_without_labels_can_be_written(tmp_path):
    """An empty annotation file needs no event label field."""
    source = wfdb.Annotation("source", "atr", np.array([], dtype=np.int64))
    output = tmp_path / "empty.atr"
    wfdb.write_annotations(output, source)

    assert output.read_bytes() == b"\x00\x00"
    reread = wfdb.read_annotations(output)
    assert reread.sample.size == 0
    assert reread.fs is None
    assert source.record_name == "source"


def test_empty_annotation_preserves_custom_labels(tmp_path):
    """An empty file can still carry sampling rate and label definitions."""
    source = wfdb.Annotation(
        "source",
        "atr",
        np.array([], dtype=np.int64),
        custom_labels=[(42, "X", "Custom event")],
        fs=250,
    )
    output = tmp_path / "empty.atr"
    source.write(output)
    reread = wfdb.read_annotations(output)

    assert reread.sample.size == 0
    assert reread.fs == 250
    assert reread.custom_labels.loc[42, "symbol"] == "X"
    assert source.custom_labels == [(42, "X", "Custom event")]


def test_empty_annotation_rejects_nonempty_event_fields(tmp_path):
    """The empty-file path does not discard inconsistent event data."""
    source = wfdb.Annotation(
        "source", "atr", np.array([], dtype=np.int64), symbol=["N"]
    )
    with pytest.raises(ValueError, match="lengths of the 'sample' and 'symbol'"):
        source.write(tmp_path / "empty.atr")


def test_digit_prefixed_annotator_round_trip(tmp_path):
    """The writer accepts digit-prefixed annotators already accepted by reads."""
    source = wfdb.read_annotations("sample-data/100.atr", stop=3600)
    path = tmp_path / "copy.16a"
    wfdb.write_annotations(path, source)
    result = wfdb.read_annotations(path)
    np.testing.assert_array_equal(result.sample, source.sample)
    assert result.extension == "16a"


@pytest.mark.parametrize("label_fields", ["symbol", "description", "label_store"])
def test_unknown_label_code_round_trip(tmp_path, label_fields):
    """Unknown numeric codes survive a read and write in every label mode."""
    source = wfdb.read_annotations("sample-data/12726.wabp", label_fields=label_fields)
    assert np.count_nonzero(source.label_store == 42) == 45
    if label_fields != "label_store":
        assert any(pd.isna(value) for value in getattr(source, label_fields))

    output = tmp_path / "copy.wabp"
    wfdb.write_annotations(output, source)
    result = wfdb.read_annotations(output, label_fields="label_store")
    np.testing.assert_array_equal(result.sample, source.sample)
    np.testing.assert_array_equal(result.label_store, source.label_store)
    assert result.aux_note == source.aux_note


def test_legacy_writer_round_trips_unknown_code(tmp_path):
    """An Annotation read with an unknown code can use its legacy writer."""
    source = wfdb.rdann("sample-data/12726", "wabp")
    assert source.label_store is not None
    source.wrann(write_fs=True, write_dir=tmp_path)
    result = wfdb.rdann(
        str(tmp_path / "12726"), "wabp", return_label_elements=["label_store"]
    )
    np.testing.assert_array_equal(result.label_store, source.label_store)


@pytest.mark.parametrize("writer", ["new", "legacy"])
def test_known_symbol_edit_survives_other_unknown_codes(tmp_path, writer):
    """An unknown label elsewhere must not discard an edited known symbol."""
    source = wfdb.rdann("sample-data/12726", "wabp")
    assert source.symbol[4] == "N"
    source.symbol[4] = "V"
    output = tmp_path / "edit.wabp"
    if writer == "new":
        wfdb.write_annotations(output, source)
    else:
        source.record_name = "edit"
        source.wrann(write_dir=tmp_path)

    result = wfdb.read_annotations(output, label_fields=["symbol", "label_store"])
    assert result.symbol[4] == "V"
    assert result.label_store[4] != source.label_store[4]
    assert np.count_nonzero(result.label_store == 42) == 45


def test_known_description_edit_survives_other_unknown_codes(tmp_path):
    """A known description edit also takes precedence over its stored code."""
    source = wfdb.read_annotations("sample-data/12726.wabp", label_fields="description")
    source.description[4] = "Premature ventricular contraction"
    output = tmp_path / "edit.wabp"
    wfdb.write_annotations(output, source)
    result = wfdb.read_annotations(output, label_fields="label_store")
    assert result.label_store[4] == 5
    assert np.count_nonzero(result.label_store == 42) == 45


def test_replacing_all_unknown_symbols_updates_their_codes(tmp_path):
    """Explicitly replacing unknown symbols changes their stored codes."""
    source = wfdb.read_annotations("sample-data/12726.wabp")
    source.symbol = ["V" if pd.isna(value) else value for value in source.symbol]
    output = tmp_path / "replaced.wabp"
    wfdb.write_annotations(output, source)
    result = wfdb.read_annotations(output, label_fields="label_store")
    assert np.count_nonzero(result.label_store == 42) == 0
    assert np.count_nonzero(result.label_store == 5) >= 45


def test_unknown_code_appears_in_label_summary():
    """A summary counts codes without a standard label name."""
    result = wfdb.read_annotations("sample-data/12726.wabp", summarize_labels=True)
    assert result.contained_labels.loc[42, "n_occurrences"] == 45
    assert pd.isna(result.contained_labels.loc[42, "symbol"])


def test_legacy_instance_writer_accepts_digit_prefixed_annotator(tmp_path):
    """The extension fix applies to the existing instance writer too."""
    source = wfdb.read_annotations("sample-data/100.atr", stop=3600)
    source.record_name = "copy"
    source.extension = "16a"
    source.wrann(write_fs=True, write_dir=tmp_path)
    assert (tmp_path / "copy.16a").exists()


@pytest.mark.parametrize(
    "path", ["memory://write-annotations/copy.atr", "memory://copy.atr"]
)
def test_memory_uri_round_trip(path):
    """A complete cloud filename writes through the existing staged writer."""
    source = wfdb.read_annotations("sample-data/100.atr", stop=3600)
    memory = fsspec.filesystem("memory")
    try:
        wfdb.write_annotations(path, source)
        result = wfdb.read_annotations(path)
        np.testing.assert_array_equal(result.sample, source.sample)
        assert result.fs == source.fs
    finally:
        if memory.exists(path):
            memory.rm(path)


@pytest.mark.parametrize("path", ["copy", "copy.hea", "copy.dat"])
def test_invalid_annotation_filename_is_rejected(path, tmp_path):
    """An output path must name an annotation file."""
    source = wfdb.read_annotations("sample-data/100.atr", stop=3600)
    with pytest.raises(ValueError):
        wfdb.write_annotations(tmp_path / path, source)
    assert not (tmp_path / path).exists()


def test_archives_and_physionet_destinations_are_rejected(tmp_path):
    """Unsupported destinations fail before writing any file."""
    source = wfdb.read_annotations("sample-data/100.atr", stop=3600)
    with pytest.raises(ValueError, match="archives is unsupported"):
        wfdb.write_annotations(tmp_path / "copy.wfdb", source)
    with pytest.raises(ValueError, match="physionet://"):
        wfdb.write_annotations("physionet://mitdb/1.0.0/copy.atr", source)


def test_annotation_object_is_required(tmp_path):
    """The writer does not accept an unrelated data object."""
    with pytest.raises(TypeError, match="annotation must be an Annotation"):
        wfdb.write_annotations(pathlib.Path(tmp_path / "copy.atr"), object())
