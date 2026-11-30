"""Tests for writing an Annotation to an explicit filename."""

import pathlib

import fsspec
import numpy as np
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


def test_write_fs_can_be_omitted(tmp_path):
    """The optional flag controls whether fs is stored in the file."""
    source = wfdb.read_annotations("sample-data/100.atr", stop=3600)
    path = tmp_path / "without_fs.atr"
    wfdb.write_annotations(path, source, write_fs=False)
    assert wfdb.read_annotations(path).fs is None


def test_digit_prefixed_annotator_round_trip(tmp_path):
    """The writer accepts digit-prefixed annotators already accepted by reads."""
    source = wfdb.read_annotations("sample-data/100.atr", stop=3600)
    path = tmp_path / "copy.16a"
    wfdb.write_annotations(path, source)
    result = wfdb.read_annotations(path)
    np.testing.assert_array_equal(result.sample, source.sample)
    assert result.extension == "16a"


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
