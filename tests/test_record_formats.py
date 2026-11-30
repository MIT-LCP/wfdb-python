"""Readable per-channel storage-format alias on Record."""

import copy
import pickle

import pytest

import wfdb


def test_formats_constructor_and_alias_share_one_list():
    formats = ["16", "212"]
    record = wfdb.Record(n_signals=2, formats=formats)
    assert record.formats is record.fmt is formats
    assert "formats" not in vars(record)

    record.formats[0] = "24"
    assert record.fmt == ["24", "212"]
    replacement = ["16", "16"]
    record.fmt = replacement
    assert record.formats is replacement
    record.formats = None
    assert record.fmt is None


def test_formats_constructor_rejects_both_spellings():
    with pytest.raises(TypeError, match="both fmt and formats"):
        wfdb.Record(fmt=["16"], formats=["24"])


def test_formats_alias_survives_copy_and_pickle():
    original = wfdb.Record(n_signals=1, formats=["16"])
    for record in (
        copy.copy(original),
        copy.deepcopy(original),
        pickle.loads(pickle.dumps(original)),
    ):
        assert record.formats is record.fmt
        assert record.formats == ["16"]
        assert "formats" not in vars(record)


def test_selected_read_and_write_use_formats_alias(tmp_path):
    record = wfdb.read_record("sample-data/100", stop=4, channels=[1])
    assert record.formats == record.fmt == ["212"]
    assert record.source_header.signals[1].format == "212"

    record.formats = ["16"]
    record.write(tmp_path / "copy")
    assert wfdb.read_header(tmp_path / "copy").signals[0].format == "16"
    assert record.formats == ["16"]


def test_multirecord_has_no_top_level_formats():
    multi = wfdb.read_record(
        "sample-data/multi-segment/041s/041s", stop=10, combine_segments=False
    )
    assert not hasattr(multi, "formats")
    assert multi.segments[0].formats is multi.segments[0].fmt
