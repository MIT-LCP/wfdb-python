"""Explicit HTTP paths for WFDB files on custom servers."""

from pathlib import Path

import fsspec
import numpy as np
import pytest

import wfdb
from tests._legacy_reader import read_mutable_record


@pytest.mark.parametrize("scheme", ["https", "http"])
def test_explicit_http_paths_read_record_and_annotation(monkeypatch, scheme):
    """A URL stem locates headers, signal files, and annotations together."""
    pytest.importorskip("aiohttp")
    base = f"{scheme}://mirror.example.org/files"
    opened = []
    original_open = fsspec.open

    def open_mirror(path, *args, **kwargs):
        if isinstance(path, str) and path.startswith(base + "/"):
            name = path.removeprefix(base + "/")
            opened.append(name)
            return original_open(str(Path("sample-data") / name), *args, **kwargs)
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(fsspec, "open", open_mirror)

    header = wfdb.read_header(base + "/100")
    record = read_mutable_record(
        base + "/100", layout="uniform", stop=4, kind="digital"
    )
    signal_read = wfdb.read_record(base + "/100", stop=4, layout="uniform")
    annotation = wfdb.read_annotations(base + "/100.atr", stop=100)
    local = read_mutable_record(
        "sample-data/100", layout="uniform", stop=4, kind="digital"
    )

    assert header.record_name == "100"
    np.testing.assert_array_equal(record.digital_signals, local.digital_signals)
    assert signal_read.signals.values.shape == (4, 2)
    assert annotation.sample_indices.size > 0
    assert {"100.hea", "100.dat", "100.atr"} <= set(opened)

    with pytest.raises(TypeError, match="unexpected keyword argument 'pn_dir'"):
        wfdb.read_header(base + "/100", pn_dir="mitdb")
    with pytest.raises(ValueError, match="Writing to HTTP URLs"):
        record.write(base + "/copy")


def test_legacy_annotation_writers_reject_http_destinations():
    """Both annotation write entry points fail before touching a URL."""
    annotation = wfdb.read_annotations("sample-data/100.atr", stop=100)
    destination = "https://mirror.example.org/files"

    with pytest.raises(ValueError, match="Writing to HTTP URLs"):
        annotation.wrann(write_dir=destination)
    with pytest.raises(ValueError, match="Writing to HTTP URLs"):
        wfdb.wrann("100", "atr", np.array([0]), symbol=["N"], write_dir=destination)
