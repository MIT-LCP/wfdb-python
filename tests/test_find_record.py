"""Explicit local record lookup and opt-in WFDB path parsing."""

import os
from pathlib import Path

import pytest

import wfdb
from tests._legacy_reader import read_mutable_record


def test_find_record_uses_first_directory_and_is_readable(tmp_path):
    """The resolved stem can be passed directly to a record reader."""
    missing = tmp_path / "missing"
    found = wfdb.find_record("100", search_path=[missing, "sample-data"])

    assert found == Path("sample-data/100").absolute()
    assert read_mutable_record(found, layout="uniform", stop=5).n_frames == 5


def test_find_record_preserves_search_order_and_dotted_stems(tmp_path):
    """A header in the first directory wins, even with dots in the name."""
    first = tmp_path / "first" / "mitdb"
    second = tmp_path / "second" / "mitdb"
    first.mkdir(parents=True)
    second.mkdir(parents=True)
    (first / "a.b.hea").touch()
    (second / "a.b.hea").touch()

    roots = [tmp_path / "first", tmp_path / "second"]
    expected = first / "a.b"
    assert wfdb.find_record("mitdb/a.b", search_path=roots) == expected
    assert wfdb.find_record("mitdb/a.b.hea", search_path=roots) == expected


def test_find_record_accepts_archive(tmp_path):
    """A local archive is returned with its extension intact."""
    archive = tmp_path / "case.wfdb"
    archive.touch()

    assert wfdb.find_record("case", search_path=[tmp_path]) == archive
    assert wfdb.find_record("case.wfdb", search_path=[tmp_path]) == archive
    (tmp_path / "case.hea").touch()
    assert wfdb.find_record("case", search_path=[tmp_path]) == tmp_path / "case"


def test_find_record_error_lists_searched_directories(tmp_path):
    """A miss identifies every local directory that was checked."""
    roots = [tmp_path / "a", tmp_path / "b"]

    with pytest.raises(FileNotFoundError) as error:
        wfdb.find_record("missing", search_path=roots)

    assert all(str(root) in str(error.value) for root in roots)


def test_find_record_rejects_ambiguous_paths(tmp_path):
    """A search path must be explicit and the record name must be relative."""
    with pytest.raises(TypeError, match="iterable of directories"):
        wfdb.find_record("100", search_path=str(tmp_path))
    with pytest.raises(TypeError, match="iterable of directories"):
        wfdb.find_record("100", search_path=os.fsencode(tmp_path))
    with pytest.raises(ValueError, match="within each search directory"):
        wfdb.find_record("../100", search_path=[tmp_path])
    with pytest.raises(ValueError, match="local directories"):
        wfdb.find_record("100", search_path=["s3://bucket/records"])
    with pytest.raises(ValueError, match="at least one directory"):
        wfdb.find_record("100", search_path=[])


def test_wfdb_search_path_is_explicit_and_local(monkeypatch, tmp_path):
    """Local WFDB entries are opt-in, including empty current-directory entries."""
    monkeypatch.delenv("WFDB", raising=False)
    assert wfdb.wfdb_search_path() == ()

    root = tmp_path / "my records"
    root.mkdir()
    monkeypatch.setenv("WFDB", f"{root}{os.pathsep}{os.pathsep}sample-data")
    assert wfdb.wfdb_search_path() == (str(root), ".", "sample-data")
    assert wfdb.find_record("100", search_path=wfdb.wfdb_search_path()) == (
        Path("sample-data/100").absolute()
    )


def test_wfdb_search_path_rejects_whitespace_separators(monkeypatch, tmp_path):
    """A C-style whitespace list does not become one nonexistent directory."""
    monkeypatch.setenv("WFDB", f". {tmp_path}")

    with pytest.raises(ValueError, match="whitespace-separated entries"):
        wfdb.wfdb_search_path()


@pytest.mark.parametrize("value", ["@paths.txt", "http://example.org/db"])
def test_wfdb_search_path_rejects_c_only_features(monkeypatch, value):
    """Unsupported C path entries fail clearly instead of being misparsed."""
    monkeypatch.setenv("WFDB", value)

    with pytest.raises(ValueError, match="indirect path or URL"):
        wfdb.wfdb_search_path()
