"""Writing selected segmented records through the modern API."""

import datetime
import shutil
import warnings

import fsspec
import numpy as np
import pytest

import wfdb
from wfdb.io.archive import WFDBArchive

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


def _fixed_record_with_gap(directory, signal_file, fmt, line):
    """Create a fixed-layout record with one data segment followed by a gap."""
    shutil.copy(f"sample-data/{signal_file}", directory / signal_file)
    (directory / "part.hea").write_text(f"part 1 200 499\n{signal_file} {line}\n")
    (directory / "gapped.hea").write_text("gapped/2 1 200 998\npart 499\n~ 499\n")
    return directory / "gapped"


def test_fixed_gap_only_window_is_rejected_before_writing(tmp_path):
    """A fixed-layout output needs a data segment to define its channels."""
    source = _fixed_record_with_gap(
        tmp_path, "binformats.d1", "16", "16 200/mV 16 0 -32766 -750 0 sig"
    )
    gaps = wfdb.read_segments(source, layout="uniform", start=600, stop=700)
    assert [segment.data for segment in gaps.segments] == [None]
    output = tmp_path / "out"
    output.mkdir()

    with pytest.raises(ValueError, match="without a data segment"):
        wfdb.write_segments(output / "copy", gaps)
    assert list(output.iterdir()) == []


@pytest.mark.parametrize("kind", ["physical", "digital"])
@pytest.mark.parametrize("layout", ["uniform", "expanded"])
def test_unwritable_source_format_uses_formats_option(tmp_path, kind, layout):
    """Format 8 segments can be written by choosing a writable format."""
    source = _fixed_record_with_gap(
        tmp_path, "binformats.d0", "8", "8 200/mV 12 0 -2047 -31143 0 sig"
    )
    parts = wfdb.read_segments(source, kind=kind, layout=layout, stop=700)
    output = tmp_path / "out"
    output.mkdir()

    with pytest.raises(ValueError, match="only supports writing"):
        wfdb.write_segments(output / "copy", parts)
    assert list(output.iterdir()) == []

    parts.write(output / "copy", formats="16")
    copied = wfdb.read_segments(output / "copy", kind=kind, layout=layout)
    assert [segment.name for segment in copied.segments] == ["copy_0001", "~"]
    assert copied.segments[0].data.metadata.channels[0].storage.format == "16"
    _assert_signal_values(
        copied.segments[0].data.signals.values,
        parts.segments[0].data.signals.values,
        kind,
        layout,
    )


def test_per_channel_formats_follow_master_order(tmp_path):
    """Each variable-layout segment receives its own channels' formats."""
    parts = wfdb.read_segments(
        VARIABLE, layout="uniform", start=25000, stop=55000, channels=[2, 0]
    )
    names = parts.metadata.channel_names
    chosen = dict(zip(names, ["16", "212"]))

    wfdb.write_segments(tmp_path / "copy", parts, formats=[chosen[n] for n in names])

    copied = wfdb.read_segments(tmp_path / "copy", layout="uniform")
    checked = 0
    for segment in copied.segments:
        if segment.data is None:
            continue
        for signal, channel in zip(
            segment.data.metadata.signals, segment.data.metadata.channels
        ):
            assert channel.storage.format == chosen[signal.name]
            checked += 1
    assert checked > 1


def test_formats_length_is_checked_before_writing(tmp_path):
    """A per-channel format list must match the selected master channels."""
    parts = wfdb.read_segments(FIXED, layout="uniform", start=74996, stop=75004)
    with pytest.raises(ValueError, match="one value per selected channel"):
        wfdb.write_segments(tmp_path / "copy", parts, formats=["16"])
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("archive", [False, True])
@pytest.mark.parametrize("header_encoding", ["classic", "json"])
def test_write_record_segmented_directory_and_archive(
    tmp_path, archive, header_encoding
):
    """write_record writes SegmentedRecordData to directories and archives."""
    source = wfdb.read_segments(
        FIXED, kind="digital", layout="uniform", start=74996, stop=75004
    )
    target = tmp_path / ("copy.wfdb" if archive else "copy")

    wfdb.write_record(target, source, header_encoding=header_encoding)

    copied = wfdb.read_segments(target, kind="digital", layout="uniform")
    assert copied.layout == "fixed"
    assert [segment.n_frames for segment in copied.segments] == [4, 4]
    for old, new in zip(source.segments, copied.segments):
        _assert_signal_values(
            new.data.signals.values, old.data.signals.values, "digital", "uniform"
        )


def test_write_record_segmented_formats_and_signal_alignment(tmp_path):
    """write_record forwards formats and signal_alignment for segmented records."""
    parts = wfdb.read_segments(
        VARIABLE, layout="uniform", start=25000, stop=55000, channels=[2, 0]
    )
    names = parts.metadata.channel_names
    chosen = dict(zip(names, ["16", "212"]))
    target = tmp_path / "formatted"
    wfdb.write_record(target, parts, formats=[chosen[n] for n in names])

    copied = wfdb.read_segments(target, layout="uniform")
    for segment in copied.segments:
        if segment.data is None:
            continue
        for signal, channel in zip(
            segment.data.metadata.signals, segment.data.metadata.channels
        ):
            assert channel.storage.format == chosen[signal.name]

    skew_dir = tmp_path / "skew"
    skew_dir.mkdir()
    shutil.copy("sample-data/test01_00s_skew.hea", skew_dir)
    shutil.copy("sample-data/test01_00s.dat", skew_dir)
    (skew_dir / "multi.hea").write_text("multi/1 4 500 4000\ntest01_00s_skew 4000\n")
    skewed = wfdb.read_segments(skew_dir / "multi", layout="uniform", stop=10)

    with pytest.raises(ValueError, match="signal_alignment"):
        wfdb.write_record(tmp_path / "skewed_copy", skewed)
    wfdb.write_record(tmp_path / "skewed_copy", skewed, signal_alignment="aligned")
    written = wfdb.read_record(tmp_path / "skewed_copy", layout="uniform")
    original = wfdb.read_record(skew_dir / "multi", layout="uniform", stop=10)
    _assert_signal_values(
        written.signals.values, original.signals.values, "physical", "uniform"
    )


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"kind": "physical"}, "kind is not supported"),
        ({"layout": "uniform"}, "layout is not supported"),
        ({"adc_gain": [200.0, 200.0]}, "adc_gain is not supported"),
        ({"baseline": [0, 0]}, "baseline is not supported"),
        (
            {"kind": "digital", "adc_gain": [200.0, 200.0]},
            "kind, adc_gain are not supported",
        ),
    ],
)
def test_write_record_segmented_rejects_single_segment_options(tmp_path, kwargs, match):
    """Single-segment-only options raise ValueError before writing any files."""
    parts = wfdb.read_segments(
        VARIABLE,
        layout="uniform",
        start=25735,
        stop=25750,
        channel_names=["ABP", "II"],
    )
    with pytest.raises(ValueError, match=match):
        wfdb.write_record(tmp_path / "copy", parts, **kwargs)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("archive", [False, True])
@pytest.mark.parametrize("header_encoding", ["classic", "json"])
def test_write_record_segmented_leading_gap_annotations_round_trip(
    tmp_path, archive, header_encoding
):
    """Windowed segmented records with a leading gap round-trip annotations."""
    source = wfdb.read_segments(
        VARIABLE,
        layout="uniform",
        start=25735,
        stop=25750,
        channel_names=["ABP", "II"],
    )
    assert source.n_frames == 15
    assert [(seg.name, seg.n_frames) for seg in source.segments] == [
        ("~", 5),
        (source.segments[1].name, 10),
    ]

    # Synthetic annotations in source coordinates spanning the 5-frame leading gap
    # (25735..25739) and the 10-frame real segment (25740..25749).
    ann_src = tmp_path / "source.atr"
    wfdb.write_annotations(
        ann_src,
        wfdb.Annotation(
            record_name="source",
            extension="atr",
            sample=np.array([25735, 25739, 25740, 25749]),
            symbol=["N", "V", "N", "A"],
            fs=source.metadata.fs,
        ),
    )
    relative = wfdb.read_annotations(
        ann_src, start=25735, stop=25750, relative_samples=True
    )
    assert list(relative.sample_indices) == [0, 4, 5, 14]

    out_dir = tmp_path / "out"
    out_dir.mkdir()
    target = out_dir / ("clip.wfdb" if archive else "clip")

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        wfdb.write_record(
            target,
            source,
            annotations={"atr": relative},
            header_encoding=header_encoding,
        )
    assert caught == []

    if archive:
        with WFDBArchive(target) as arc:
            assert sorted(arc.namelist()) == [
                "clip.atr",
                "clip.hea",
                "clip_0002.dat",
                "clip_0002.hea",
                "clip_layout.hea",
            ]

    read_ann = wfdb.read_annotations(target, annotator="atr")
    assert list(read_ann.sample_indices) == [0, 4, 5, 14]
    assert list(read_ann.symbols) == ["N", "V", "N", "A"]

    copied = wfdb.read_segments(target, layout="uniform")
    assert copied.n_frames == 15
    assert [(seg.name, seg.n_frames) for seg in copied.segments] == [
        ("~", 5),
        ("clip_0002", 10),
    ]
    _assert_signal_values(
        copied.segments[1].data.signals.values,
        source.segments[1].data.signals.values,
        "physical",
        "uniform",
    )


def test_write_segments_and_method_support_annotations_and_cloud(tmp_path):
    """write_segments and SegmentedRecordData.write share annotation support."""
    source = wfdb.read_segments(
        FIXED, kind="digital", layout="uniform", start=74996, stop=75004
    )
    ann = wfdb.Annotation(
        record_name="x",
        extension="atr",
        sample=np.array([0, 4, 7]),
        symbol=["N", "N", "V"],
        fs=source.metadata.fs,
    )

    arc_path = tmp_path / "via_func.wfdb"
    wfdb.write_segments(arc_path, source, annotations={"atr": ann, "qrs": ann})
    for annotator in ("atr", "qrs"):
        result = wfdb.read_annotations(arc_path, annotator=annotator)
        assert list(result.sample_indices) == [0, 4, 7]

    dir_path = tmp_path / "via_method"
    source.write(dir_path, annotations={"atr": ann})
    result = wfdb.read_annotations(dir_path, annotator="atr")
    assert list(result.sample_indices) == [0, 4, 7]

    cloud_path = "memory://write-segments-ann/copy"
    memory = fsspec.filesystem("memory")
    try:
        wfdb.write_record(cloud_path, source, annotations={"atr": ann})
        cloud_ann = wfdb.read_annotations(cloud_path + ".atr")
        assert list(cloud_ann.sample_indices) == [0, 4, 7]
    finally:
        if memory.exists("/write-segments-ann"):
            memory.rm("/write-segments-ann", recursive=True)


def test_segmented_annotations_out_of_range_warn_and_error(tmp_path):
    """Annotation position checks compare against data.n_frames (including gaps)."""
    source = wfdb.read_segments(
        VARIABLE,
        layout="uniform",
        start=25735,
        stop=25750,
        channel_names=["ABP", "II"],
    )
    assert source.n_frames == 15

    # All samples outside [0, 15) -> ValueError before writing any files.
    absolute = wfdb.Annotation(
        record_name="x",
        extension="atr",
        sample=np.array([25735, 25740, 25749]),
        symbol=["N", "N", "N"],
    )
    with pytest.raises(ValueError, match="has 15 frames.*relative_samples=True"):
        wfdb.write_record(tmp_path / "abs.wfdb", source, annotations={"atr": absolute})
    assert list(tmp_path.iterdir()) == []

    at_boundary = wfdb.Annotation(
        record_name="x",
        extension="atr",
        sample=np.array([15]),
        symbol=["N"],
    )
    with pytest.raises(ValueError, match="has 15 frames"):
        wfdb.write_record(
            tmp_path / "boundary.wfdb", source, annotations={"atr": at_boundary}
        )
    assert list(tmp_path.iterdir()) == []

    # Some samples outside [0, 15) -> UserWarning, record and annotations still written.
    partial = wfdb.Annotation(
        record_name="x",
        extension="atr",
        sample=np.array([5, 15]),
        symbol=["N", "V"],
    )
    with pytest.warns(UserWarning, match="are outside the record.*has 15 frames"):
        wfdb.write_record(tmp_path / "warn.wfdb", source, annotations={"atr": partial})
    read_ann = wfdb.read_annotations(tmp_path / "warn.wfdb", annotator="atr")
    assert list(read_ann.sample_indices) == [5, 15]


def test_segmented_invalid_or_unwritable_annotations_preserve_destination(tmp_path):
    """Bad annotations fail before creating or replacing output files."""
    source = wfdb.read_segments(
        FIXED, kind="digital", layout="uniform", start=74996, stop=75004
    )
    valid = wfdb.Annotation(
        record_name="x", extension="atr", sample=np.array([0]), symbol=["N"]
    )
    unlabelled = wfdb.Annotation(
        record_name="x", extension="atr", sample=np.array([0, 1])
    )

    with pytest.raises(TypeError, match="mapping of annotator names"):
        wfdb.write_record(tmp_path / "copy.wfdb", source, annotations=["atr"])
    with pytest.raises(ValueError, match="extension of a record file"):
        wfdb.write_record(tmp_path / "copy.wfdb", source, annotations={"hea": valid})
    with pytest.raises(ValueError, match="label field"):
        wfdb.write_record(tmp_path / "copy", source, annotations={"atr": unlabelled})
    assert list(tmp_path.iterdir()) == []

    archive = tmp_path / "existing.wfdb"
    wfdb.write_record(archive, source, annotations={"atr": valid})
    before = archive.read_bytes()
    with pytest.raises(ValueError, match="label field"):
        wfdb.write_record(archive, source, annotations={"atr": unlabelled})
    assert archive.read_bytes() == before
