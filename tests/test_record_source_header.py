"""Keep source metadata separate from selected records."""

import copy
import datetime
import pickle

import numpy as np
import pytest

import wfdb
from wfdb.io import _header, record


class SlottedRecord(wfdb.Record):
    """A user-defined record with extra state outside its attribute dict."""

    __slots__ = ("tag",)


@pytest.mark.parametrize(
    ("date_suffix", "expected_date"),
    [("", None), (" 01/02/2020", datetime.date(2020, 2, 1))],
)
def test_parsed_record_line_preserves_base_time(date_suffix, expected_date):
    """Materializing a typed record line keeps time with or without a date."""
    parsed = _header._parse_header_fields(f"test 0 360 10 12:34:56{date_suffix}\n")
    header = record._record_from_header_fields(parsed)

    assert isinstance(parsed.record_fields, _header._ParsedRecordLine)
    assert parsed.record_fields.base_time == datetime.time(12, 34, 56)
    assert header.base_time == datetime.time(12, 34, 56)
    assert header.base_date == expected_date
    if expected_date is not None:
        assert header.base_datetime == datetime.datetime.combine(
            expected_date, datetime.time(12, 34, 56)
        )


def test_cached_single_segment_reads_keep_source_fields_unchanged():
    """Editing one loaded window does not change another or the cached source."""
    path = "sample-data/100"
    cache = {}

    def read(sampfrom, sampto, channels):
        return record._rdrecord(
            record_name=path,
            sampfrom=sampfrom,
            sampto=sampto,
            channels=channels,
            physical=False,
            pn_dir=None,
            m2s=True,
            smooth_frames=True,
            ignore_skew=False,
            return_res=64,
            force_channels=True,
            channel_names=None,
            warn_empty=False,
            wfdb_archive=None,
            header_cache=cache,
        )

    first = read(2, 6, [1])
    source_read = first._read_source
    assert isinstance(source_read.header, _header._ParsedSingleSegmentHeader)
    assert (source_read.start, source_read.stop, source_read.channels) == (2, 6, (1,))
    assert source_read.header.record_fields.sig_len == 650000
    first.sig_name[0] = "changed"
    first.file_name[0] = "changed.dat"
    first.sig_len = 999
    first.comments.append("changed")

    assert source_read.header.signals[1].sig_name == "V5"
    assert source_read.header.comments == (
        "unnecessary comment",
        "69 M 1085 1629 x1",
        "Aldomet, Inderal",
    )

    second = read(10, 12, [0])
    expected = wfdb.rdrecord(path, sampfrom=10, sampto=12, channels=[0], physical=False)
    assert second.sig_name == ["MLII"]
    assert second.sig_len == 2
    assert second.n_sig == 1
    assert second.file_name == ["100.dat"]
    np.testing.assert_array_equal(second.d_signal, expected.d_signal)

    source = cache[(path, None)].source
    assert isinstance(source, _header._ParsedSingleSegmentHeader)
    assert source.record_fields.sig_len == 650000
    assert [signal.sig_name for signal in source.signals] == ["MLII", "V5"]
    assert [signal.file_name for signal in source.signals] == ["100.dat"] * 2


def test_inferred_length_does_not_change_source_header(monkeypatch):
    """Direct and cached reads keep an omitted source length unset."""
    path = "sample-data/100-no-len"
    direct = wfdb.rdrecord(path, sampfrom=2, sampto=6)
    assert direct.sig_len == 4
    assert direct._read_source.header.record_fields.sig_len is None

    seen_source_lengths = []
    original_read = record._rdrecord

    def capture_read(*args, **kwargs):
        loaded = original_read(*args, **kwargs)
        seen_source_lengths.append(loaded._read_source.header.record_fields.sig_len)
        return loaded

    monkeypatch.setattr(record, "_rdrecord", capture_read)
    chunks = list(wfdb.iter_dataframes(path, chunk_size=2, sampfrom=2, sampto=6))

    assert [len(chunk) for chunk in chunks] == [2, 2]
    assert seen_source_lengths == [None, None]


@pytest.mark.parametrize("m2s", [True, False])
def test_multisegment_read_keeps_original_header_and_selection(m2s):
    """Flattened and segmented views retain the source's full segment list."""
    path = "sample-data/multi-segment/041s/041s"
    selected = wfdb.rdrecord(path, sampfrom=500, sampto=1500, channels=[1], m2s=m2s)

    source = selected._read_source
    assert isinstance(source.header, _header._ParsedMultiSegmentHeader)
    assert (source.start, source.stop, source.channels) == (500, 1500, (1,))
    assert source.header.record_fields.sig_len == 2000
    assert [
        (segment.seg_name, segment.seg_len) for segment in source.header.segments
    ] == [
        ("041s01", 1000),
        ("041s02", 1000),
    ]


@pytest.mark.parametrize("m2s", [True, False])
def test_private_read_source_is_not_pickled(m2s):
    """Saved records do not depend on the new private source type."""
    path = "sample-data/multi-segment/041s/041s"
    loaded = wfdb.rdrecord(path, sampto=8, m2s=m2s)
    restored = pickle.loads(pickle.dumps(loaded))

    assert not hasattr(restored, "_read_source")
    if m2s:
        assert restored == loaded
    else:
        assert all(
            not hasattr(segment, "_read_source")
            for segment in restored.segments
            if segment is not None
        )


def test_slotted_record_state_survives_pickle_and_deepcopy():
    """Subclass slots survive both operations, with distinct provenance rules."""
    selected = SlottedRecord()
    selected.tag = "kept"
    selected._read_source = wfdb.rdrecord("sample-data/100", sampto=2)._read_source

    pickled = pickle.loads(pickle.dumps(selected))
    copied = copy.copy(selected)
    deep_copied = copy.deepcopy(selected)
    for restored in (pickled, copied, deep_copied):
        assert isinstance(restored, SlottedRecord)
        assert restored.tag == "kept"
    assert not hasattr(pickled, "_read_source")
    assert copied.source_header == selected.source_header
    assert deep_copied.source_header == selected.source_header


def test_parsed_signal_lines_keep_skew_with_their_signals():
    """Signals sharing a file can carry different skew values."""
    source = record._read_header_fields("sample-data/100skew", pn_dir=None)

    assert isinstance(source, _header._ParsedSingleSegmentHeader)
    assert [signal.file_name for signal in source.signals] == ["100.dat"] * 2
    assert [signal.skew for signal in source.signals] == [None, 3]
    header = record._record_from_header_fields(source)
    assert header.skew == [None, 3]


def test_single_header_projection_preserves_legacy_state_and_mutability():
    """Parsed signal lines become independent legacy lists without extra state."""
    source = record._read_header_fields("sample-data/100skew", pn_dir=None)
    header = record._record_from_header_fields(source)

    assert set(vars(header)) == set(vars(wfdb.Record()))
    for field in _header.RECORD_SPECS.index:
        if field != "n_seg":
            assert getattr(header, field) == getattr(source.record_fields, field)
    for field in _header.SIGNAL_SPECS.index:
        assert getattr(header, field) == [
            getattr(signal, field) for signal in source.signals
        ]
    assert pickle.loads(pickle.dumps(header)) == header

    copied = copy.deepcopy(header)
    copied.skew[1] = 0
    copied.sig_name[0] = "edited"
    assert header.skew == [None, 3]
    assert header.sig_name[0] != "edited"
    assert source.signals[1].skew == 3


def test_header_without_signal_lines_keeps_unset_channel_fields():
    """An empty single-segment header retains the legacy None values."""
    parsed = _header._parse_header_fields("empty 0 360 10\n")
    header = record._record_from_header_fields(parsed)

    assert set(vars(header)) == set(vars(wfdb.Record()))
    assert header.n_sig == 0
    assert all(getattr(header, field) is None for field in _header.SIGNAL_SPECS.index)


def test_parsed_segment_lines_keep_names_with_lengths():
    """Empty and layout segments retain their lengths in parsed headers."""
    path = "sample-data/multi-segment/p000878/p000878-2137-10-26-16-57"
    source = record._read_header_fields(path, pn_dir=None)

    assert isinstance(source, _header._ParsedMultiSegmentHeader)
    assert [(segment.seg_name, segment.seg_len) for segment in source.segments[:3]] == [
        ("3269321_layout", 0),
        ("~", 3750),
        ("3269321_0001", 2000),
    ]

    header = record._record_from_header_fields(source)
    assert header.seg_name[:3] == ["3269321_layout", "~", "3269321_0001"]
    assert header.seg_len[:3] == [0, 3750, 2000]
    header.seg_name[1] = "changed"
    assert source.segments[1].seg_name == "~"


@pytest.mark.parametrize(
    ("path", "layout"),
    [
        ("sample-data/multi-segment/041s/041s", "fixed"),
        (
            "sample-data/multi-segment/p000878/p000878-2137-10-26-16-57",
            "variable",
        ),
    ],
)
def test_segment_header_projection_preserves_legacy_state(path, layout):
    """Parsed segment pairs become independent lists on MultiRecord."""
    source = record._read_header_fields(path, pn_dir=None)
    header = record._record_from_header_fields(source)

    assert set(vars(header)) == set(vars(wfdb.MultiRecord())) | {"n_seg"}
    assert header.layout == layout
    assert header.n_seg == len(source.segments)
    for field in _header.RECORD_SPECS.index:
        assert getattr(header, field) == getattr(source.record_fields, field)
    assert header.seg_name == [segment.seg_name for segment in source.segments]
    assert header.seg_len == [segment.seg_len for segment in source.segments]
    assert vars(pickle.loads(pickle.dumps(header))) == vars(header)

    copied = copy.deepcopy(header)
    copied.seg_name[0] = "edited"
    assert header.seg_name[0] != "edited"
    assert source.segments[0].seg_name != "edited"
