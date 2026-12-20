"""Header text uses one decoding rule and preserves comment content."""

import io
import zipfile
from pathlib import Path

import fsspec
import pytest

import wfdb
from wfdb.io import download
from wfdb.io.archive import WFDBArchive


@pytest.mark.parametrize("source", ["local", "cloud", "archive"])
def test_unicode_header_round_trip(tmp_path, source):
    """UTF-8 labels and comments survive every supported destination.

    Comments are written directly after the "#", and the reader removes one
    space after it, so a comment that starts with a space loses that space.
    """
    data = wfdb.read_record(
        "sample-data/100", kind="physical", layout="uniform", stop=4
    )
    data = data.with_channels(names=["ÉCG lead II", "V5"], units=["µV", "mV"])
    comments = ("  leading space", "#hash", "trailing space  ", "café °C")
    data = data.with_comments(comments)
    if source == "cloud":
        path = f"memory://header-text/{tmp_path.name}/copy"
    elif source == "archive":
        path = tmp_path / "copy.wfdb"
    else:
        path = tmp_path / "copy"

    data.write(path)
    header = wfdb.read_header(path)
    assert header.signals[0].name == "ÉCG lead II"
    assert header.signals[0].units == "µV"
    read_back = (" leading space",) + comments[1:]
    assert header.comments == read_back
    assert (
        wfdb.read_record(path, kind="physical", layout="uniform").metadata.comments
        == read_back
    )


@pytest.mark.parametrize("source", ["local", "cloud", "archive"])
def test_latin1_header_preserves_degree_units(tmp_path, source):
    """A published Latin-1 sample header retains its degree signs."""
    content = Path("sample-data/test_generator_2.hea").read_bytes()
    assert content.count(b"\xb0") == 2
    if source == "cloud":
        path = f"memory://header-text/{tmp_path.name}/test_generator_2"
        with fsspec.open(path + ".hea", "wb") as output:
            output.write(content)
    elif source == "archive":
        path = tmp_path / "test_generator_2.wfdb"
        with zipfile.ZipFile(path, "w") as archive:
            archive.writestr("test_generator_2.hea", content)
    else:
        path = tmp_path / "test_generator_2"
        path.with_suffix(".hea").write_bytes(content)

    header = wfdb.read_header(path)
    assert header.signals[8].units == "°"
    assert header.signals[9].units == "°"


def test_rewriting_latin1_header_uses_utf8(tmp_path):
    """A legacy header is rewritten with UTF-8 text and the same units."""
    data = wfdb.read_record(
        "sample-data/test_generator_2", kind="digital", layout="expanded", stop=1
    )
    destination = tmp_path / "copy"
    data.write(destination)
    content = destination.with_suffix(".hea").read_bytes()
    assert content.count("°".encode()) == 2
    assert wfdb.read_header(destination).signals[8].units == "°"


def test_archive_add_file_keeps_unicode_header(tmp_path):
    """Adding an existing UTF-8 header to an archive keeps its labels."""
    data = wfdb.read_record("sample-data/100", layout="uniform", stop=4)
    data.with_channels(names=["ÉCG II", "V5"]).write(tmp_path / "copy")
    path = tmp_path / "copy.wfdb"
    with WFDBArchive(path, mode="w") as archive:
        archive.add_file(tmp_path / "copy.hea")
        archive.add_file(tmp_path / "copy.dat")
    assert wfdb.read_header(path).signals[0].name == "ÉCG II"


def test_comments_keep_edge_spaces_and_hashes_with_crlf(tmp_path):
    """Comment text survives while structural lines retain old trimming."""
    path = tmp_path / "rec"
    path.with_suffix(".hea").write_bytes(
        b"rec 1 250 2   \r\n"
        b"rec.dat 16 200/mV 16 0 0 0 0 I   \r\n"
        b"# #hash\r\n"
        b"#  leading space \r\n"
        b"# trailing space  \r\n"
    )
    header = wfdb.read_header(path)
    assert header.signals[0].name == "I"
    assert header.comments == ("#hash", " leading space ", "trailing space  ")


@pytest.mark.parametrize(
    ("comment", "encoding"),
    [
        ("wait\x85 then more", "latin-1"),
        ("a\u2028b", "utf-8"),
        ("a\x1bb", "utf-8"),
    ],
)
def test_non_line_break_characters_do_not_split_comments(tmp_path, comment, encoding):
    """Only LF, not other Unicode separators, ends a header line."""
    path = tmp_path / "rec.hea"
    path.write_bytes(
        b"rec 1 250 2\nrec.dat 16 200/mV 16 0 0 0 0 I\n"
        + ("# " + comment + "\n").encode(encoding)
    )
    assert wfdb.read_header(tmp_path / "rec").comments == (comment,)


def test_unicode_separator_in_signal_name_does_not_split_line(tmp_path):
    """A Unicode separator inside a legacy name stays on its signal line."""
    name = "ML\u2028II"
    path = tmp_path / "rec.hea"
    path.write_bytes(
        b"rec 1 250 2\n" + f"rec.dat 16 200/mV 16 0 0 0 0 {name}\n".encode()
    )
    assert wfdb.read_header(tmp_path / "rec").signals[0].name == name


def test_physionet_header_uses_same_decoder(monkeypatch):
    """The PhysioNet helper reads UTF-8 and legacy Latin-1 as whole files."""
    content = b"rec 0 250 2\n# caf\xc3\xa9\n"
    monkeypatch.setattr(download, "_open_pn_file", lambda *args: io.BytesIO(content))
    assert download._stream_header("rec.hea", "db/1.0.0").endswith("café\n")

    content = b"rec 0 250 2\n# 37\xb0 C\n"
    assert download._stream_header("rec.hea", "db/1.0.0").endswith("37° C\n")
