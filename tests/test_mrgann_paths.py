"""Path handling in the legacy annotation merge function."""

import shutil
from pathlib import Path

import numpy as np

import wfdb
from wfdb.io import annotation as annotation_module


def test_mrgann_reads_and_writes_in_dotted_directory(tmp_path):
    """Directory dots and Path objects do not split the annotator incorrectly."""
    folder = tmp_path / "study.v1"
    folder.mkdir()
    for name in ("100.hea", "100.atr"):
        shutil.copy(Path("sample-data") / name, folder / name)

    source = folder / "100.atr"
    output = folder / "combined.atr"
    merged = wfdb.mrgann(source, str(source), out_file_name=output)

    original = wfdb.read_annotations(source)
    assert merged.record_name == "combined"
    assert merged.extension == "atr"
    np.testing.assert_array_equal(merged.sample, np.sort(np.tile(original.sample, 2)))
    assert not output.exists()

    wfdb.mrgann(source, source, out_file_name=output, record_only=False)
    written = wfdb.read_annotations(output)
    np.testing.assert_array_equal(written.sample, merged.sample)


def test_mrgann_accepts_dot_slash_paths(tmp_path, monkeypatch):
    """A leading ./ is part of the path, not the extension separator."""
    for name in ("100.hea", "100.atr"):
        shutil.copy(Path("sample-data") / name, tmp_path / name)
    monkeypatch.chdir(tmp_path)

    merged = wfdb.mrgann("./100.atr", Path("100.atr"), "./combined.atr")

    assert merged.record_name == "combined"
    assert merged.extension == "atr"


def test_mrgann_keeps_dots_in_remote_record_path(monkeypatch):
    """Version dots in a URI do not become an annotation extension."""
    original_rdann = annotation_module.rdann
    opened = []

    def read_local(stem, extension):
        opened.append((stem, extension))
        return original_rdann("sample-data/100", "atr")

    monkeypatch.setattr(annotation_module, "rdann", read_local)
    path = "physionet://mitdb/1.0.0/100.atr"

    wfdb.mrgann(path, path)

    assert opened == [("physionet://mitdb/1.0.0/100", "atr")] * 2
