"""Header files use the same line endings on every platform."""

import builtins
import zipfile

import numpy as np
import pytest

import wfdb
from wfdb.io import util


@pytest.fixture
def windows_text_mode(monkeypatch):
    """Translate newlines as Windows text mode does when none is requested."""

    def open_like_windows(file, mode="r", *args, newline=None, **kwargs):
        if "w" in mode and "b" not in mode and newline is None:
            newline = "\r\n"
        return builtins.open(file, mode, *args, newline=newline, **kwargs)

    monkeypatch.setattr(util, "open", open_like_windows, raising=False)


def _record():
    return wfdb.Record(
        record_name="lines",
        n_sig=1,
        fs=100,
        sig_name=["I"],
        units=["mV"],
        fmt=["16"],
        adc_gain=[200.0],
        baseline=[0],
        comments=["a comment"],
        d_signal=np.array([[1], [2], [3]], dtype=np.int16),
    )


def test_lines_to_file_writes_lf(tmp_path, windows_text_mode):
    """Lines end in a bare newline even where text mode would add CR."""
    util.lines_to_file("lines.hea", str(tmp_path), ["first", "second"])

    assert (tmp_path / "lines.hea").read_bytes() == b"first\nsecond\n"


def test_folder_and_archive_headers_have_same_bytes(tmp_path, windows_text_mode):
    """A header written to a folder matches the one written to an archive."""
    folder = tmp_path / "folder"
    folder.mkdir()
    wfdb.write_record(folder / "lines", _record())
    wfdb.write_record(tmp_path / "lines.wfdb", _record())

    folder_header = (folder / "lines.hea").read_bytes()
    with zipfile.ZipFile(tmp_path / "lines.wfdb") as archive:
        archive_header = archive.read("lines.hea")

    assert b"\r" not in folder_header
    assert folder_header == archive_header
