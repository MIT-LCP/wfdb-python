"""Segment descriptors for preserved and combined multi-segment reads."""

import pickle
from dataclasses import FrozenInstanceError

import pytest

import wfdb
from tests._legacy_reader import read_mutable_record

VARIABLE = "sample-data/multi-segment/s25047/s25047-2704-05-04-10-44"


def test_header_only_fixed_layout_segment_views():
    """Master-header references give segment ranges without loading data."""
    multi = wfdb.rdheader("sample-data/multi-segment/041s/041s")
    views = multi.segment_views

    assert isinstance(multi, wfdb.MultiRecord)
    assert isinstance(views[0], wfdb.SegmentView)
    assert views[0].index == 0
    assert views[0].name == multi.seg_name[0]
    assert views[0].kind == "data"
    assert (views[0].start, views[0].stop) == (0, multi.seg_len[0])
    assert views[0].n_frames == multi.seg_len[0]
    assert pickle.loads(pickle.dumps(views)) == views
    with pytest.raises(FrozenInstanceError):
        views[0].kind = "gap"


def test_selected_variable_layout_distinguishes_layout_gap_and_data():
    """Offsets in both result forms refer to the returned frame selection."""
    header = wfdb.read_header(VARIABLE)
    bundle = wfdb.read_multi_segment_headers(VARIABLE)
    multi = read_mutable_record(
        VARIABLE, layout="uniform", start=25735, stop=25750, combine_segments=False
    )
    combined = read_mutable_record(VARIABLE, layout="uniform", start=25735, stop=25750)

    assert [(ref.name, ref.n_frames) for ref in header.segments[:3]] == [
        ("3234460_layout", 0),
        ("~", 25740),
        ("3234460_0001", 28637),
    ]
    assert bundle.signal_reference == header.segments[0]
    assert bundle.signal_header.n_frames == 0
    assert multi.source_selection == combined.source_selection
    assert combined.source_selection.start == 25735
    assert combined.source_selection.stop == 25750
    assert [
        (view.kind, view.name, view.start, view.stop) for view in multi.segment_views
    ] == [
        ("layout", "3234460_layout", 0, 0),
        ("gap", "~", 0, 5),
        ("data", "3234460_0001", 5, 15),
    ]
    assert [view.n_frames for view in multi.segment_views] == [0, 5, 10]
    assert multi.segments[1] is None
    assert [
        (segment.kind, segment.n_frames) for segment in combined.source_segments
    ] == [
        ("gap", 5),
        ("data", 10),
    ]
    assert [
        (view.name, view.start, view.stop) for view in multi.segment_views[1:]
    ] == list(combined.source_segments)


def test_fixed_layout_descriptors_relate_source_and_selected_frames():
    """Header references keep source lengths while both result views clip them."""
    path = "sample-data/multi-segment/041s/041s"
    header = wfdb.read_header(path)
    bundle = wfdb.read_multi_segment_headers(path)
    preserved = read_mutable_record(
        path, layout="uniform", start=900, stop=1100, combine_segments=False
    )
    combined = read_mutable_record(path, layout="uniform", start=900, stop=1100)
    signals = wfdb.read_record(path, start=900, stop=1100, layout="uniform")

    assert [(ref.name, ref.n_frames) for ref in header.segments] == [
        ("041s01", 1000),
        ("041s02", 1000),
    ]
    assert bundle.signal_reference == header.segments[0]
    assert bundle.signal_header.record_name == "041s01"
    assert preserved.source_selection == combined.source_selection
    assert combined.source_selection.start == 900
    assert combined.source_selection.stop == 1100
    assert [
        (view.kind, view.name, view.start, view.stop)
        for view in preserved.segment_views
    ] == [
        ("data", "041s01", 0, 100),
        ("data", "041s02", 100, 200),
    ]
    assert [
        (part.name, part.start, part.stop) for part in combined.source_segments
    ] == [
        ("041s01", 0, 100),
        ("041s02", 100, 200),
    ]
    assert tuple(combined.source_segments) == signals.source_segments


def test_unloaded_data_segment_is_not_called_a_gap():
    """A missing selected channel can leave a data segment's Record absent."""
    multi = read_mutable_record(
        VARIABLE,
        layout="uniform",
        start=25740,
        stop=25750,
        channel_names=["ABP"],
        force_channels=True,
        combine_segments=False,
    )

    assert multi.segments[1] is None
    assert multi.segment_views[1].kind == "data"
    assert multi.segment_views[1].name == "3234460_0001"
    assert multi.segment_views[1].n_frames == 10


def test_segment_views_snapshot_follows_mutable_master_fields():
    """A new access reflects edits without retaining another mutable model."""
    multi = wfdb.MultiRecord(seg_name=["a", "~"], seg_len=[2, 3])
    before = multi.segment_views

    multi.seg_len[0] = 4
    assert before[1].start == 2
    assert multi.segment_views[1].start == 4

    multi.seg_name.append("b")
    assert multi.segment_views is None
    assert hasattr(multi, "segment_views")
    multi.seg_len.append(1)
    assert multi.segment_views[-1] == wfdb.SegmentView(2, "b", 7, 8, "data")


def test_declared_layout_takes_precedence_over_zero_length():
    """A declared fixed layout does not turn a zero-length part into layout."""
    multi = wfdb.MultiRecord(seg_name=["a", "b"], seg_len=[0, 5], layout="fixed")
    assert [view.kind for view in multi.segment_views] == ["data", "data"]

    multi.layout = "variable"
    assert [view.kind for view in multi.segment_views] == ["layout", "data"]

    multi.layout = None
    assert [view.kind for view in multi.segment_views] == ["layout", "data"]


@pytest.mark.parametrize(
    "names,lengths",
    [
        (None, None),
        (["a"], None),
        (["a"], [2.0]),
        (["a"], [-1]),
        (["a"], [True]),
        ("a", [2]),
    ],
)
def test_incomplete_segment_fields_have_no_view(names, lengths):
    """Mid-edit or invalid master fields do not raise from the property."""
    multi = wfdb.MultiRecord(seg_name=names, seg_len=lengths)
    assert multi.segment_views is None
