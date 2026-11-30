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
        pn_dir="mitdb",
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
                "pn_dir": "mitdb",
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


def test_invalid_label_fields_use_new_name():
    """Invalid label options report the public argument name."""
    with pytest.raises(ValueError, match="label_fields must be a list"):
        wfdb.read_annotations("sample-data/100.atr", label_fields=["unknown"])


def test_positional_options_are_rejected():
    """Only the source path is positional in the new API."""
    with pytest.raises(TypeError):
        wfdb.read_annotations("sample-data/100.atr", 10)
