"""Tests for writing annotation files together with a record."""

import os

import fsspec
import numpy as np
import pytest

import wfdb
from tests._legacy_reader import read_mutable_record
from wfdb.io.archive import WFDBArchive


@pytest.fixture
def record():
    return wfdb.read_record("sample-data/100", stop=2000, layout="uniform")


@pytest.fixture
def annotations():
    return wfdb.read_annotations("sample-data/100.atr", stop=2000)


def _assert_same_annotations(result, expected):
    np.testing.assert_array_equal(result.sample_indices, expected.sample_indices)
    assert list(result.symbols) == list(expected.symbols)


def test_archive_holds_record_and_annotations(tmp_path, record, annotations):
    """Each annotator is written into the archive, named after the record."""
    path = tmp_path / "copy.wfdb"
    record.write(path, annotations={"atr": annotations, "qrs": annotations})

    assert os.listdir(tmp_path) == ["copy.wfdb"]
    with WFDBArchive(path) as archive:
        assert sorted(archive.namelist()) == [
            "copy.atr",
            "copy.dat",
            "copy.hea",
            "copy.qrs",
        ]
    for annotator in ("atr", "qrs"):
        result = wfdb.read_annotations(path, annotator=annotator)
        _assert_same_annotations(result, annotations)
    read = wfdb.read_record(path, layout="uniform")
    np.testing.assert_array_equal(read.signals.values, record.signals.values)


def test_record_stem_writes_annotation_files_alongside(tmp_path, record, annotations):
    """Without an archive, the annotation files are written next to the header."""
    record.write(tmp_path / "copy", annotations={"atr": annotations})

    assert sorted(os.listdir(tmp_path)) == ["copy.atr", "copy.dat", "copy.hea"]
    result = wfdb.read_annotations(tmp_path / "copy.atr")
    _assert_same_annotations(result, annotations)


def test_write_record_with_record_and_record_data(tmp_path, record, annotations):
    """write_record passes annotations on for both kinds of record."""
    legacy = read_mutable_record(
        "sample-data/100", layout="uniform", stop=2000, kind="digital"
    )
    wfdb.write_record(
        tmp_path / "legacy.wfdb", legacy, annotations={"atr": annotations}
    )
    wfdb.write_record(tmp_path / "data.wfdb", record, annotations={"atr": annotations})

    for name in ("legacy", "data"):
        result = wfdb.read_annotations(tmp_path / f"{name}.wfdb", annotator="atr")
        _assert_same_annotations(result, annotations)


def test_write_signals_with_annotations(tmp_path, annotations):
    """write_signals accepts the same annotations argument."""
    path = tmp_path / "new.wfdb"
    wfdb.write_signals(
        path,
        np.zeros((2000, 1)),
        fs=360,
        kind="physical",
        formats="16",
        channel_names=["MLII"],
        units=["mV"],
        annotations={"atr": annotations},
    )
    result = wfdb.read_annotations(path, annotator="atr")
    _assert_same_annotations(result, annotations)


def test_cloud_stem_with_annotations(record, annotations):
    """Annotation files are written next to a record in cloud storage."""
    path = "memory://write-record-annotations/copy"
    memory = fsspec.filesystem("memory")
    try:
        record.write(path, annotations={"atr": annotations})
        result = wfdb.read_annotations(path + ".atr")
        _assert_same_annotations(result, annotations)
    finally:
        for suffix in (".hea", ".dat", ".atr"):
            if memory.exists(path + suffix):
                memory.rm(path + suffix)


@pytest.mark.parametrize("name", ["copy", "copy.wfdb"])
def test_relative_paths(tmp_path, monkeypatch, record, annotations, name):
    """A relative path is relative to the current directory, not doubled."""
    (tmp_path / "out").mkdir()
    monkeypatch.chdir(tmp_path)
    record.write(f"out/{name}", annotations={"atr": annotations})
    wfdb.write_record(f"out/other-{name}", record)

    assert not (tmp_path / "out" / "out").exists()
    for stem in ("copy", "other-copy"):
        if name.endswith(".wfdb"):
            assert (tmp_path / "out" / f"{stem}.wfdb").is_file()
        else:
            assert (tmp_path / "out" / f"{stem}.hea").is_file()


def test_relative_archive_path_without_annotations(tmp_path, monkeypatch):
    """write_signals places a relative archive path in the right directory."""
    (tmp_path / "out").mkdir()
    monkeypatch.chdir(tmp_path)
    wfdb.write_signals(
        "out/new.wfdb",
        np.zeros((4, 1)),
        fs=360,
        kind="physical",
        formats="16",
        channel_names=["MLII"],
        units=["mV"],
    )
    assert os.listdir(tmp_path / "out") == ["new.wfdb"]


@pytest.mark.parametrize(
    ("value", "error", "match"),
    [
        (["atr"], TypeError, "mapping of annotator names"),
        ({"atr": 5}, TypeError, "must be an Annotation"),
        ({"a.b": None}, ValueError, "Invalid annotator name"),
        ({"": None}, ValueError, "Invalid annotator name"),
        ({"hea": None}, ValueError, "extension of a record file"),
        ({"DAT": None}, ValueError, "extension of a record file"),
        ({"atr": None, "ATR": None}, ValueError, "differ only in case"),
    ],
)
@pytest.mark.parametrize("name", ["copy", "copy.wfdb"])
def test_invalid_annotations_write_nothing(
    tmp_path, record, annotations, value, error, match, name
):
    """An invalid annotations argument is reported before any file is written."""
    value = (
        {k: annotations if v is None else v for k, v in value.items()}
        if isinstance(value, dict)
        else value
    )
    with pytest.raises(error, match=match):
        record.write(tmp_path / name, annotations=value)
    assert os.listdir(tmp_path) == []


@pytest.mark.parametrize("name", ["copy", "copy.wfdb"])
def test_unwritable_annotation_writes_nothing(tmp_path, record, annotations, name):
    """An annotation that cannot be encoded leaves no record files behind."""
    unlabelled = wfdb.Annotation(
        record_name="copy", extension="atr", sample=np.array([1, 2])
    )
    with pytest.raises(ValueError, match="label field"):
        record.write(
            tmp_path / name, annotations={"atr": annotations, "bad": unlabelled}
        )
    assert os.listdir(tmp_path) == []


def test_failed_write_keeps_existing_archive(tmp_path, record, annotations):
    """A failed write leaves an existing archive unchanged."""
    path = tmp_path / "copy.wfdb"
    record.write(path, annotations={"atr": annotations})
    before = path.read_bytes()
    unlabelled = wfdb.Annotation(
        record_name="copy", extension="atr", sample=np.array([1, 2])
    )
    with pytest.raises(ValueError, match="label field"):
        record.write(path, annotations={"atr": unlabelled})
    assert path.read_bytes() == before
    assert os.listdir(tmp_path) == ["copy.wfdb"]


def test_annotations_of_a_selection_need_relative_samples(tmp_path):
    """Annotations with absolute sample numbers do not fit a selection."""
    record = wfdb.read_record(
        "sample-data/100", start=1000, stop=2000, layout="uniform"
    )
    absolute = wfdb.read_annotations("sample-data/100.atr", start=1000, stop=2000)
    with pytest.raises(ValueError, match="relative_samples=True"):
        record.write(tmp_path / "sel.wfdb", annotations={"atr": absolute})
    assert os.listdir(tmp_path) == []

    relative = wfdb.read_annotations(
        "sample-data/100.atr", start=1000, stop=2000, relative_samples=True
    )
    record.write(tmp_path / "sel.wfdb", annotations={"atr": relative})
    result = wfdb.read_annotations(tmp_path / "sel.wfdb", annotator="atr")
    _assert_same_annotations(result, relative)


def test_some_annotations_outside_the_record_warn(tmp_path, annotations):
    """A few annotations past the end of the record give a warning."""
    record = wfdb.read_record("sample-data/100", stop=1000, layout="uniform")
    with pytest.warns(UserWarning, match="are outside the record"):
        record.write(tmp_path / "copy.wfdb", annotations={"atr": annotations})
    result = wfdb.read_annotations(tmp_path / "copy.wfdb", annotator="atr")
    _assert_same_annotations(result, annotations)


def test_expanded_record_frame_count(tmp_path):
    """Annotation positions are compared with frames, not samples."""
    record = wfdb.read_record("sample-data/test01_00s_frame", stop=4, layout="expanded")
    annotation = wfdb.Annotation(
        record_name="x", extension="atr", sample=np.array([3]), symbol=["N"]
    )
    record.write(tmp_path / "copy.wfdb", annotations={"atr": annotation})
    late = wfdb.Annotation(
        record_name="x", extension="atr", sample=np.array([4]), symbol=["N"]
    )
    with pytest.raises(ValueError, match="has 4 frames"):
        record.write(tmp_path / "late.wfdb", annotations={"atr": late})
