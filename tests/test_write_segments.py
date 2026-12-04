"""Writing selected segmented records through the modern API."""

import datetime
import shutil

import fsspec
import numpy as np
import pytest

import wfdb

FIXED = "sample-data/multi-segment/fixed1/v102s"
VARIABLE = "sample-data/multi-segment/s25047/s25047-2704-05-04-10-44"


def _assert_signal_values(actual, expected, kind, layout):
    """Compare values and missing positions across both loaded layouts."""
    current = actual if layout == "expanded" else (actual,)
    original = expected if layout == "expanded" else (expected,)
    for values, baseline in zip(current, original):
        if kind == "digital":
            np.testing.assert_array_equal(
                np.ma.getmaskarray(values), np.ma.getmaskarray(baseline)
            )
            np.testing.assert_array_equal(values.compressed(), baseline.compressed())
        else:
            np.testing.assert_allclose(values, baseline, rtol=0, atol=1e-10)


@pytest.mark.parametrize("kind", ["physical", "digital"])
@pytest.mark.parametrize("layout", ["uniform", "expanded"])
def test_fixed_window_round_trip_and_combined_values(tmp_path, kind, layout):
    """Both readers see the same selected fixed-layout values and order."""
    options = {
        "kind": kind,
        "layout": layout,
        "start": 74996,
        "stop": 75004,
        "channels": [3, 0],
    }
    source = wfdb.read_segments(FIXED, **options)
    target = tmp_path / "copy"

    wfdb.write_segments(target, source)

    copied = wfdb.read_segments(target, kind=kind, layout=layout)
    assert copied.layout == "fixed"
    assert [segment.n_frames for segment in copied.segments] == [4, 4]
    assert [segment.name for segment in copied.segments] == [
        "copy_0001",
        "copy_0002",
    ]
    for old, new in zip(source.segments, copied.segments):
        _assert_signal_values(
            new.data.signals.values, old.data.signals.values, kind, layout
        )
    combined = wfdb.read_record(FIXED, **options)
    written = wfdb.read_record(target, kind=kind, layout=layout)
    _assert_signal_values(written.signals.values, combined.signals.values, kind, layout)


@pytest.mark.parametrize("kind", ["physical", "digital"])
@pytest.mark.parametrize("layout", ["uniform", "expanded"])
def test_variable_gap_and_missing_channel_round_trip(tmp_path, kind, layout):
    """The layout header selects channels; missing ones remain missing."""
    options = {
        "kind": kind,
        "layout": layout,
        "start": 25735,
        "stop": 25750,
        "channel_names": ["ABP", "II"],
    }
    source = wfdb.read_segments(VARIABLE, **options)
    target = tmp_path / "copy"

    source.write(target)

    copied = wfdb.read_segments(target, kind=kind, layout=layout)
    assert copied.layout == "variable"
    assert copied.metadata.channel_names == ("ABP", "II")
    assert [(segment.name, segment.n_frames) for segment in copied.segments] == [
        ("~", 5),
        ("copy_0002", 10),
    ]
    assert [signal.name for signal in copied.segments[1].data.metadata.signals] == [
        "II"
    ]
    _assert_signal_values(
        copied.segments[1].data.signals.values,
        source.segments[1].data.signals.values,
        kind,
        layout,
    )
    original_combined = wfdb.read_record(VARIABLE, **options)
    new_combined = wfdb.read_record(target, kind=kind, layout=layout)
    _assert_signal_values(
        new_combined.signals.values, original_combined.signals.values, kind, layout
    )


def test_zero_channel_real_segments_become_gaps(tmp_path):
    """Segments with no selected values keep their duration as null entries."""
    source = wfdb.read_segments(
        VARIABLE, layout="uniform", stop=60000, channel_names=["ABP"]
    )
    target = tmp_path / "copy"

    wfdb.write_segments(target, source)

    copied = wfdb.read_segments(target, layout="uniform")
    assert len(copied.segments) == len(source.segments)
    assert all(segment.name == "~" for segment in copied.segments)
    assert [segment.n_frames for segment in copied.segments] == [
        segment.n_frames for segment in source.segments
    ]
    assert not list(tmp_path.glob("copy_*.dat"))


def test_edited_segment_and_shifted_time_write_current_view(tmp_path):
    """Written headers and samples come from edits, never source provenance."""
    source = wfdb.read_segments(
        VARIABLE,
        layout="uniform",
        start=25735,
        stop=25750,
        channel_names=["ABP", "II"],
    )
    original = source.segments[1].data
    edited = source.with_segment(
        1, original.with_values(original.signals.values + 0.1)
    ).shift_time(datetime.timedelta(days=2))
    target = tmp_path / "copy"

    wfdb.write_segments(target, edited)

    copied = wfdb.read_segments(target, layout="uniform")
    assert copied.metadata.base_datetime == edited.metadata.base_datetime
    np.testing.assert_allclose(
        copied.segments[1].data.signals.values,
        edited.segments[1].data.signals.values,
        rtol=0,
        atol=0.01,
    )
    for header in tmp_path.glob("*.hea"):
        original_date = source.source_header.base_date.strftime("%d/%m/%Y")
        assert original_date.encode() not in header.read_bytes()
    assert source.source_header.base_date.year == 2704


@pytest.mark.parametrize("archive", [False, True])
def test_archive_and_cloud_targets(tmp_path, archive):
    """Staged outputs remain readable from an archive or memory cloud."""
    source = wfdb.read_segments(
        FIXED, kind="digital", layout="uniform", start=74996, stop=75004
    )
    if archive:
        target = tmp_path / "copy.wfdb"
    else:
        target = "memory://write-segments/copy"

    wfdb.write_segments(target, source)

    copied = wfdb.read_segments(target, kind="digital", layout="uniform")
    for old, new in zip(source.segments, copied.segments):
        _assert_signal_values(
            new.data.signals.values, old.data.signals.values, "digital", "uniform"
        )
    if not archive:
        fsspec.filesystem("memory").rm("/write-segments", recursive=True)


def test_later_segment_error_leaves_destination_empty(tmp_path):
    """A failed second segment discards the already staged first one."""
    source = wfdb.read_segments(
        FIXED, kind="digital", layout="uniform", start=74996, stop=75004
    )
    source.segments[1].data.signals.values[0, 0] = 10**9

    with pytest.raises(ValueError):
        wfdb.write_segments(tmp_path / "copy", source)

    assert list(tmp_path.iterdir()) == []


def test_failed_rewrite_preserves_existing_files(tmp_path):
    """Staging leaves an older complete record intact on a later error."""
    source = wfdb.read_segments(
        FIXED, kind="digital", layout="uniform", start=74996, stop=75004
    )
    target = tmp_path / "copy"
    wfdb.write_segments(target, source)
    before = {path.name: path.read_bytes() for path in tmp_path.iterdir()}
    source.segments[1].data.signals.values[0, 0] = 10**9

    with pytest.raises(ValueError):
        wfdb.write_segments(target, source)

    assert {path.name: path.read_bytes() for path in tmp_path.iterdir()} == before


def test_replacing_existing_segment_files_warns(tmp_path):
    """A successful rewrite reports every destination file it replaces."""
    source = wfdb.read_segments(
        FIXED, kind="digital", layout="uniform", start=74996, stop=75004
    )
    target = tmp_path / "copy"
    wfdb.write_segments(target, source)

    with pytest.warns(UserWarning, match="replaces existing files"):
        wfdb.write_segments(target, source)


def test_skewed_segment_requires_alignment(tmp_path):
    """Segment writes retain the explicit alignment contract."""
    shutil.copy("sample-data/test01_00s_skew.hea", tmp_path)
    shutil.copy("sample-data/test01_00s.dat", tmp_path)
    (tmp_path / "multi.hea").write_text("multi/1 4 500 4000\ntest01_00s_skew 4000\n")
    source = wfdb.read_segments(
        tmp_path / "multi",
        layout="uniform",
        stop=10,
    )

    with pytest.raises(ValueError, match="signal_alignment"):
        wfdb.write_segments(tmp_path / "copy", source)
    assert not list(tmp_path.glob("copy*"))
    wfdb.write_segments(tmp_path / "copy", source, signal_alignment="aligned")
    copied = wfdb.read_record(tmp_path / "copy", layout="uniform")
    original = wfdb.read_record(tmp_path / "multi", layout="uniform", stop=10)
    _assert_signal_values(
        copied.signals.values, original.signals.values, "physical", "uniform"
    )
