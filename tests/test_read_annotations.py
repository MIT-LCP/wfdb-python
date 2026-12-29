"""Tests for the annotation reader with explicit argument names."""

import pathlib
import zipfile

import fsspec
import numpy as np
import pytest

import wfdb
from wfdb.io import annotation as annotation_module


def test_filename_and_stem_match_rdann():
    """A full filename and an explicit annotator select the same file."""
    expected = wfdb.rdann("sample-data/100", "atr", sampto=3600)
    from_filename = wfdb.read_annotations("sample-data/100.atr", stop=3600)
    from_stem = wfdb.io.read_annotations(
        pathlib.Path("sample-data/100"), annotator="atr", stop=3600
    )
    from_filename_with_annotator = wfdb.read_annotations(
        "sample-data/100.atr", annotator="atr", stop=3600
    )

    for actual in (from_filename, from_stem, from_filename_with_annotator):
        assert isinstance(actual, wfdb.Annotation)
        assert actual.record_name == expected.record_name
        assert actual.extension == expected.extension
        assert actual.fs == expected.fs
        np.testing.assert_array_equal(actual.sample, expected.sample)
        assert actual.symbol == expected.symbol


def test_selected_labels_and_relative_samples_match_rdann():
    """Range, label, and summary options keep the legacy read semantics."""
    actual = wfdb.read_annotations(
        "sample-data/100.atr",
        start=1000,
        stop=3600,
        relative_samples=True,
        label_fields=["label_store", "description"],
        summarize_labels=True,
    )
    expected = wfdb.rdann(
        "sample-data/100",
        "atr",
        sampfrom=1000,
        sampto=3600,
        shift_samps=True,
        return_label_elements=["label_store", "description"],
        summarize_labels=True,
    )

    np.testing.assert_array_equal(actual.sample, expected.sample)
    np.testing.assert_array_equal(actual.label_store, expected.label_store)
    assert actual.description == expected.description
    assert actual.symbol == expected.symbol
    assert actual.contained_labels.equals(expected.contained_labels)


def test_archive_requires_annotator_and_matches_rdann(tmp_path):
    """The annotator identifies a file inside a local archive."""
    archive_path = tmp_path / "100.wfdb"
    with zipfile.ZipFile(archive_path, "w") as archive:
        for suffix in ("hea", "dat", "atr"):
            archive.write(f"sample-data/100.{suffix}", arcname=f"100.{suffix}")

    with pytest.raises(ValueError, match="annotator is required"):
        wfdb.read_annotations(archive_path)

    actual = wfdb.read_annotations(archive_path, annotator="atr", stop=3600)
    expected = wfdb.rdann(archive_path, "atr", sampto=3600)
    np.testing.assert_array_equal(actual.sample, expected.sample)
    assert actual.fs == expected.fs


def test_memory_uri_uses_full_annotation_filename():
    """A cloud path is split without losing its URI scheme."""
    uri = "memory://read-annotations/100.atr"
    memory = fsspec.filesystem("memory")
    memory.pipe(uri, pathlib.Path("sample-data/100.atr").read_bytes())
    try:
        actual = wfdb.read_annotations(uri, stop=3600)
        expected = wfdb.rdann("memory://read-annotations/100", "atr", sampto=3600)
        np.testing.assert_array_equal(actual.sample, expected.sample)
    finally:
        memory.rm(uri)


def test_annotator_starting_with_digit(tmp_path):
    """Numeric prefixes such as the Long-Term ST Database's 16a work."""
    annotation_path = tmp_path / "100.16a"
    annotation_path.write_bytes(pathlib.Path("sample-data/100.atr").read_bytes())
    inferred = wfdb.read_annotations(annotation_path, stop=3600)
    explicit = wfdb.read_annotations(tmp_path / "100", annotator="16a", stop=3600)
    expected = wfdb.rdann(str(tmp_path / "100"), "16a", sampto=3600)
    np.testing.assert_array_equal(inferred.sample, expected.sample)
    np.testing.assert_array_equal(explicit.sample, expected.sample)


def test_all_arguments_forward_to_rdann(monkeypatch):
    """Each public keyword maps to the matching legacy reader option."""
    calls = []

    def fake_rdann(*args, **kwargs):
        calls.append((args, kwargs))
        return object()

    monkeypatch.setattr(annotation_module, "rdann", fake_rdann)
    result = wfdb.read_annotations(
        "100",
        annotator="atr",
        start=10,
        stop=20,
        relative_samples=True,
        label_fields=["description"],
        summarize_labels=True,
    )
    assert result is not None
    assert calls == [
        (
            ("100", "atr"),
            {
                "sampfrom": 10,
                "sampto": 20,
                "shift_samps": True,
                "pn_dir": None,
                "return_label_elements": ["description"],
                "summarize_labels": True,
            },
        )
    ]


@pytest.mark.parametrize(
    ("kwargs", "error", "message"),
    [
        ({"start": -1}, ValueError, "start must be a non-negative integer"),
        ({"start": 10, "stop": 5}, ValueError, "stop must be greater than start"),
        ({"stop": "10"}, TypeError, "stop must be an integer"),
    ],
)
def test_range_errors_use_new_names(kwargs, error, message):
    """Range validation reports the public argument names."""
    with pytest.raises(error, match=message):
        wfdb.read_annotations("sample-data/100.atr", **kwargs)


def test_filename_needs_an_extension():
    """A record stem needs an explicit annotator."""
    with pytest.raises(ValueError, match="annotation extension"):
        wfdb.read_annotations("sample-data/100")


@pytest.mark.parametrize("extension", ["hea", "dat", "mat", "csv", "edf", "wav"])
def test_record_and_other_file_extensions_are_not_inferred(extension):
    """A mistaken record or data filename must not be decoded as annotations."""
    with pytest.raises(ValueError, match="non-annotation extension"):
        wfdb.read_annotations(f"sample-data/100.{extension}")


@pytest.mark.parametrize("annotator", ["", ".atr", "atr/qrs", "atr.qrs"])
def test_invalid_annotator_is_rejected(annotator):
    """The annotator is one extension, without its leading dot."""
    with pytest.raises(ValueError, match="annotator must be a non-empty extension"):
        wfdb.read_annotations("sample-data/100", annotator=annotator)


def test_mismatched_filename_and_annotator_are_rejected():
    """Conflicting file suffixes must not silently form a new filename."""
    with pytest.raises(ValueError, match="path ends in .atr but annotator is 'qrs'"):
        wfdb.read_annotations("sample-data/100.atr", annotator="qrs")


def test_invalid_label_fields_use_new_name():
    """Invalid label options report the public argument name."""
    with pytest.raises(ValueError, match="label_fields must contain only"):
        wfdb.read_annotations("sample-data/100.atr", label_fields=["unknown"])
    with pytest.raises(TypeError, match="label_fields must be a string"):
        wfdb.read_annotations("sample-data/100.atr", label_fields=5)


def test_positional_options_are_rejected():
    """Only the source path is positional in the new API."""
    with pytest.raises(TypeError):
        wfdb.read_annotations("sample-data/100.atr", 10)


def test_read_notes_before_stop(tmp_path):
    """Keep a trailing NUL in the note but skip its padding and the stop sample."""
    path = tmp_path / "notes.atr"
    path.write_bytes(
        b"\x0a\x04"  # N at sample 10
        b"\x03\xfc\xe9\xff\x00\x00"  # Three note bytes and one padding byte
        b"\x0a\x14"  # V at sample 20
        b"\x02\xfcAB"  # Even length, no padding
        b"\x0a\x04"  # N at sample 30
        b"\x00\x00"
    )

    ann = wfdb.read_annotations(path, stop=30)
    assert ann.sample_indices.tolist() == [10, 20]
    assert ann.symbols == ["N", "V"]
    assert ann.notes == ["éÿ\x00", "AB"]
