"""Temporary byte comparisons while both header serializers exist."""

from datetime import date, time
from pathlib import Path

import numpy as np
import pytest

import wfdb
from wfdb.io import _header

HEADERS = tuple(sorted(Path("sample-data").rglob("*.hea")))


def _files(root):
    """Capture every file a write produced, including a partial write."""
    return {
        path.relative_to(root).as_posix(): path.read_bytes()
        for path in root.rglob("*")
        if path.is_file()
    }


def _compare_writes(tmp_path, monkeypatch, write):
    """Write through each serializer and compare outcomes and all file bytes."""
    outcomes = []
    for legacy in (True, False):
        root = tmp_path / ("legacy" if legacy else "explicit")
        root.mkdir()
        with monkeypatch.context() as patch:
            if legacy:
                patch.setattr(
                    _header.HeaderMixin,
                    "wr_header_file",
                    _header.HeaderMixin._legacy_wr_header_file,
                )
                patch.setattr(
                    _header.MultiHeaderMixin,
                    "wr_header_file",
                    _header.MultiHeaderMixin._legacy_wr_header_file,
                )
            try:
                write(root / "copy")
            except Exception as error:
                outcome = (type(error), str(error).replace(str(root), "<root>"))
            else:
                outcome = None
        outcomes.append((outcome, _files(root)))
    assert outcomes[0] == outcomes[1]
    return outcomes[0]


@pytest.mark.parametrize("header", HEADERS, ids=lambda path: str(path))
@pytest.mark.parametrize("kind", ["physical", "digital"])
@pytest.mark.parametrize("layout", ["uniform", "expanded"])
def test_sample_record_bytes_match_legacy_header_serializer(
    tmp_path, monkeypatch, header, kind, layout
):
    """Every readable sample header writes identical files in both paths."""
    try:
        source = wfdb.read_record(
            header.with_suffix(""),
            stop=8,
            kind=kind,
            layout=layout,
            combine_segments=True,
        )
    except (FileNotFoundError, ValueError, NotImplementedError, IndexError) as error:
        pytest.skip(f"sample cannot be read in this mode: {type(error).__name__}")
    if not isinstance(source, wfdb.Record) or source.n_sig == 0:
        pytest.skip("sample has no loaded signal values")

    def write(path):
        wfdb.write_record(path, source, signal_alignment="aligned")

    _compare_writes(tmp_path, monkeypatch, write)


def test_record_line_details_match_legacy_header_serializer(tmp_path, monkeypatch):
    """Counter, fractional frequency, date, time, and comments keep their bytes."""
    record = wfdb.Record(
        record_name="source",
        n_sig=1,
        fs=128.0,
        counter_freq=250.25,
        base_counter=12,
        sig_len=3,
        base_time=time(8, 26, 4, 120000),
        base_date=date(2020, 2, 3),
        comments=["record comment"],
        sig_name=["I"],
        units=["mV"],
        fmt=["16"],
        adc_gain=[200.0],
        baseline=[0],
        d_signal=np.array([[1], [2], [3]], dtype="int16"),
    )

    def write(path):
        wfdb.write_record(path, record)

    outcome, files = _compare_writes(tmp_path, monkeypatch, write)
    assert outcome is None
    assert "copy.hea" in files


def test_masked_mixed_formats_match_legacy_header_serializer(tmp_path, monkeypatch):
    """The array writer preserves both format-specific missing markers."""
    values = np.ma.array(
        [[1, 2], [0, 0], [3, 4]],
        mask=[[False, False], [True, True], [False, False]],
        dtype="int16",
    )

    def write(path):
        wfdb.write_signals(
            path,
            values,
            fs=125,
            kind="digital",
            formats=["16", "212"],
            channel_names=["I", "II"],
            units=["mV", "mV"],
            adc_gain=[200.0, 200.0],
            baseline=[0, 0],
        )

    outcome, files = _compare_writes(tmp_path, monkeypatch, write)
    assert outcome is None
    assert "copy.hea" in files


@pytest.mark.parametrize("kind", ["physical", "digital"])
@pytest.mark.parametrize("layout", ["uniform", "expanded"])
def test_full_flattened_multi_segment_bytes_match(tmp_path, monkeypatch, kind, layout):
    """A full-length flattened multi-segment write has identical bytes."""
    source = wfdb.read_record(
        "sample-data/multi-segment/041s/041s", kind=kind, layout=layout
    )

    def write(path):
        wfdb.write_record(path, source, signal_alignment="aligned")

    outcome, files = _compare_writes(tmp_path, monkeypatch, write)
    assert outcome is None
    assert "copy.hea" in files


def test_signal_read_write_bytes_match_legacy_header_serializer(tmp_path, monkeypatch):
    """SignalRead.write uses the same header bytes through either path."""
    read = wfdb.read_signals(
        "sample-data/100", kind="digital", layout="uniform", stop=32
    )

    def write(path):
        read.write(path)

    outcome, files = _compare_writes(tmp_path, monkeypatch, write)
    assert outcome is None
    assert "copy.hea" in files


def test_multi_segment_header_matches_legacy_serializer(tmp_path, monkeypatch):
    """A master header and its segment files remain byte-identical."""

    def write(path):
        segments = []
        for index in range(2):
            segment = wfdb.Record(
                record_name=f"part{index}",
                n_sig=1,
                fs=100,
                sig_len=3,
                sig_name=["I"],
                units=["mV"],
                fmt=["16"],
                adc_gain=[200.0],
                baseline=[0],
                d_signal=np.array([[index], [index + 1], [index + 2]]),
            )
            segment.set_d_features()
            segment.set_defaults()
            segments.append(segment)
        multi = wfdb.MultiRecord(
            record_name="copy",
            n_sig=1,
            fs=100,
            sig_len=6,
            seg_name=[segment.record_name for segment in segments],
            seg_len=[3, 3],
            segments=segments,
            layout="fixed",
        )
        multi.wrsamp(write_dir=str(path.parent))

    outcome, files = _compare_writes(tmp_path, monkeypatch, write)
    assert outcome is None
    assert "copy.hea" in files
