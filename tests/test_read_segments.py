"""Segment-preserving modern reads and their selected source coordinates."""

import copy
import datetime
import pickle
from pathlib import Path

import fsspec
import numpy as np
import pytest

import wfdb
from wfdb.io.archive import create_archive

FIXED = "sample-data/multi-segment/fixed1/v102s"
VARIABLE = "sample-data/multi-segment/s25047/s25047-2704-05-04-10-44"
ABSENT = "sample-data/multi-segment/p000878/p000878-2137-10-26-16-57"
OLD_PICKLES = Path(__file__).parent / "fixtures" / "segmented_v6_0"


def _combine_for_test(read, kind, layout):
    """Pad absent channels and gaps to compare with a combined read."""
    names = [
        read.channel_header.signals[channel].name
        for channel in read.source_selection.channels
    ]
    frames = read.n_frames
    lengths = [
        read.channel_header.signals[channel].samples_per_frame or 1
        for channel in read.source_selection.channels
    ]
    shape = (frames, len(names))
    if layout == "uniform":
        result = (
            np.full(shape, np.nan)
            if kind == "physical"
            else np.ma.masked_all(shape, dtype="int64")
        )
    else:
        result = [
            np.full(frames * factor, np.nan)
            if kind == "physical"
            else np.ma.masked_all(frames * factor, dtype="int64")
            for factor in lengths
        ]
    for segment in read.segments:
        if segment.data is None:
            continue
        present = [signal.name for signal in segment.data.metadata.signals]
        for channel, name in enumerate(names):
            if name not in present:
                continue
            local = present.index(name)
            first = segment.master_start - read.source_selection.start
            last = segment.master_stop - read.source_selection.start
            if layout == "uniform":
                result[first:last, channel] = segment.data.signals.values[:, local]
            else:
                factor = lengths[channel]
                result[channel][first * factor : last * factor] = (
                    segment.data.signals.values[local]
                )
    return result if layout == "uniform" else tuple(result)


def _assert_values_match(actual, expected, kind, layout):
    """Compare valid values and missing positions independently."""
    arrays = actual if layout == "expanded" else (actual,)
    reference = expected if layout == "expanded" else (expected,)
    for values, baseline in zip(arrays, reference):
        assert values.shape == baseline.shape
        if kind == "digital":
            np.testing.assert_array_equal(
                np.ma.getmaskarray(values), np.ma.getmaskarray(baseline)
            )
            np.testing.assert_array_equal(values.compressed(), baseline.compressed())
        else:
            np.testing.assert_allclose(values, baseline, rtol=0, atol=1e-12)


@pytest.mark.parametrize("kind", ["physical", "digital"])
@pytest.mark.parametrize("layout", ["uniform", "expanded"])
def test_fixed_boundary_matches_combined_read(kind, layout):
    """Two clipped fixed-layout segments preserve order and values."""
    options = {
        "kind": kind,
        "layout": layout,
        "start": 74996,
        "stop": 75004,
        "channels": [3, 0],
    }
    read = wfdb.read_segments(FIXED, **options)
    combined = wfdb.read_record(FIXED, **options)
    assert isinstance(read, wfdb.SegmentedRecordData)
    assert read.layout == "fixed"
    assert read.source_header.record_name == "v102s"
    assert read.channel_header.record_name == "v102s_1"
    assert read.source_selection == combined.source_selection
    assert [
        (part.name, part.master_start, part.master_stop) for part in read.segments
    ] == [
        ("v102s_1", 74996, 75000),
        ("v102s_2", 75000, 75004),
    ]
    assert [(part.start, part.stop) for part in combined.source_segments] == [
        (0, 4),
        (4, 8),
    ]
    assert all(isinstance(part.data, wfdb.RecordData) for part in read.segments)
    assert [part.data.source_header.record_name for part in read.segments] == [
        "v102s_1",
        "v102s_2",
    ]
    assert read.segments[0].data.source_selection.start == 74996
    assert read.segments[1].data.source_selection.start == 0
    _assert_values_match(
        _combine_for_test(read, kind, layout), combined.signals.values, kind, layout
    )


@pytest.mark.parametrize("kind", ["physical", "digital"])
@pytest.mark.parametrize("layout", ["uniform", "expanded"])
def test_variable_layout_gap_and_absent_channel_match_combined(kind, layout):
    """Layout stays outside entries; missing channels get no invented data."""
    options = {
        "kind": kind,
        "layout": layout,
        "start": 25735,
        "stop": 25750,
        "channel_names": ["ABP", "II"],
    }
    read = wfdb.read_segments(VARIABLE, **options)
    combined = wfdb.read_record(VARIABLE, **options)
    assert read.layout == "variable"
    assert read.channel_header.record_name == "3234460_layout"
    assert read.channel_header.n_frames == 0
    assert [
        (part.name, part.master_start, part.master_stop) for part in read.segments
    ] == [
        ("~", 25735, 25740),
        ("3234460_0001", 25740, 25750),
    ]
    assert read.segments[0].data is None
    assert [channel.name for channel in read.segments[1].data.metadata.signals] == [
        "II"
    ]
    _assert_values_match(
        _combine_for_test(read, kind, layout), combined.signals.values, kind, layout
    )


@pytest.mark.parametrize("kind", ["physical", "digital"])
@pytest.mark.parametrize("layout", ["uniform", "expanded"])
def test_real_segment_without_selected_channel_is_not_a_gap(tmp_path, kind, layout):
    """An absent variable-layout channel leaves a real zero-channel entry."""
    read = wfdb.read_segments(
        ABSENT,
        kind=kind,
        layout=layout,
        start=3750,
        stop=3755,
        channel_names=["ABP"],
    )
    assert len(read.segments) == 1
    segment = read.segments[0]
    assert segment.name == "3269321_0001"
    assert segment.n_frames == 5
    assert segment.data is not None
    assert segment.data.metadata.n_frames == 5
    assert segment.data.metadata.n_signals == 0
    assert segment.data.source_header.record_name == segment.name
    assert segment.data.source_selection.start == 0
    if layout == "uniform":
        assert segment.data.signals.values.shape == (5, 0)
    else:
        assert segment.data.signals.values == ()
    assert segment.data.to_physical().metadata.n_signals == 0
    assert segment.data.to_digital().metadata.n_signals == 0
    with pytest.raises(ValueError, match="no selected channels"):
        segment.data.write(tmp_path / "empty")
    assert not (tmp_path / "empty.hea").exists()


@pytest.mark.parametrize("layout", ["uniform", "expanded"])
def test_gap_only_window_keeps_header_and_range(layout):
    """An all-gap selection still explains its source and selected channels."""
    read = wfdb.read_segments(
        ABSENT, kind="digital", layout=layout, start=0, stop=5, channels=[3]
    )
    assert read.channel_header.record_name == "3269321_layout"
    assert read.source_selection.channels == (3,)
    assert read.n_frames == 5
    assert [
        (part.name, part.master_start, part.master_stop, part.data)
        for part in read.segments
    ] == [("~", 0, 5, None)]
    for restored in (pickle.loads(pickle.dumps(read)), copy.deepcopy(read)):
        assert restored.source_header == read.source_header
        assert restored.channel_header == read.channel_header
        assert restored.source_selection == read.source_selection
        assert [
            (part.name, part.master_start, part.master_stop, part.data)
            for part in restored.segments
        ] == [("~", 0, 5, None)]


def test_segment_can_be_written_on_its_own(tmp_path):
    """A selected segment retains the header and local selection it needs."""
    read = wfdb.read_segments(
        FIXED, kind="digital", layout="uniform", start=74996, stop=75004
    )
    part = read.segments[0].data
    destination = tmp_path / "part"
    part.write(destination)
    restored = wfdb.read_record(destination, kind="digital", layout="uniform")
    np.testing.assert_array_equal(restored.signals.values, part.signals.values)


@pytest.mark.parametrize("layout", ["uniform", "expanded"])
def test_raw_alignment_is_applied_to_each_segment(tmp_path, layout):
    """The alignment option reaches the selected segment decoder."""
    from shutil import copyfile

    for name in ("test01_00s_skew.hea", "test01_00s.dat"):
        copyfile(f"sample-data/{name}", tmp_path / name)
    header = wfdb.read_header("sample-data/test01_00s_skew")
    (tmp_path / "multi.hea").write_text(
        f"multi/1 {header.n_signals} {header.fs:g} {header.n_frames}\n"
        f"test01_00s_skew {header.n_frames}\n"
    )
    options = {"kind": "digital", "layout": layout, "start": 10, "stop": 20}
    raw = (
        wfdb.read_segments(tmp_path / "multi", signal_alignment="raw", **options)
        .segments[0]
        .data
    )
    aligned = (
        wfdb.read_segments(tmp_path / "multi", signal_alignment="aligned", **options)
        .segments[0]
        .data
    )
    direct = wfdb.read_record(
        tmp_path / "test01_00s_skew", signal_alignment="raw", **options
    )
    arrays = raw.signals.values if layout == "expanded" else (raw.signals.values,)
    expected = (
        direct.signals.values if layout == "expanded" else (direct.signals.values,)
    )
    aligned_arrays = (
        aligned.signals.values if layout == "expanded" else (aligned.signals.values,)
    )
    for actual, reference in zip(arrays, expected):
        np.testing.assert_array_equal(actual, reference)
    assert any(
        not np.array_equal(actual, shifted)
        for actual, shifted in zip(arrays, aligned_arrays)
    )


@pytest.mark.parametrize("layout", ["uniform", "expanded"])
def test_mismatched_calibration_does_not_block_uncombined_digital_read(layout):
    """Each variable-layout segment keeps its own digital calibration."""
    path = "sample-data/multi-segment/s00001/s00001-2896-10-10-00-31"
    options = {
        "kind": "digital",
        "layout": layout,
        "start": 2225802,
        "stop": 2225810,
    }
    combined = wfdb.read_record(path, **options)
    read = wfdb.read_segments(path, **options)
    assert len(read.segments) == 2
    assert all(part.data is not None for part in read.segments)
    assert read.segments[0].data.source_header.record_name != (
        read.segments[1].data.source_header.record_name
    )
    assert combined.metadata.signals[2].adc_gain == 122
    assert [part.data.metadata.signals[1].adc_gain for part in read.segments] == [
        26,
        66,
    ]


def test_single_segment_source_and_invalid_names_are_clear():
    """The reader expects a multi-segment master and validated selectors."""
    with pytest.raises(ValueError, match="requires a multi-segment record"):
        wfdb.read_segments("sample-data/100", layout="uniform")
    with pytest.raises(ValueError, match="Unknown channel name"):
        wfdb.read_segments(FIXED, layout="uniform", channel_names=["MISSING"])
    with pytest.raises(ValueError, match="None of the requested channel names"):
        wfdb.read_segments(
            FIXED,
            layout="uniform",
            channel_names=["MISSING"],
            missing_channels="ignore",
        )
    with pytest.raises(ValueError, match="channels must be indices"):
        wfdb.read_segments(FIXED, layout="uniform", channels=[99])
    with pytest.raises(TypeError, match="required keyword-only argument: 'layout'"):
        wfdb.read_segments(FIXED)


@pytest.mark.parametrize("remote", [False, True])
def test_archive_matches_directory(tmp_path, remote):
    """Segment headers and samples are found in local and remote archives."""
    root = "sample-data/multi-segment/fixed1"
    files = [f"{root}/v102s.hea"]
    for name in ("v102s_1", "v102s_2", "v102s_3"):
        files.append(f"{root}/{name}.hea")
    files.append(f"{root}/v102s.dat")
    archive = tmp_path / "v102s.wfdb"
    create_archive(files, archive)
    if remote:
        fsspec.filesystem("memory").pipe(
            "/read-segments/v102s.wfdb", archive.read_bytes()
        )
        source = "memory://read-segments/v102s.wfdb"
    else:
        source = archive
    options = {"layout": "uniform", "kind": "digital", "start": 74996, "stop": 75004}
    expected = wfdb.read_segments(FIXED, **options)
    actual = wfdb.read_segments(source, **options)
    assert [
        (part.name, part.master_start, part.master_stop) for part in actual.segments
    ] == [
        (part.name, part.master_start, part.master_stop) for part in expected.segments
    ]
    for source, target in zip(expected.segments, actual.segments):
        np.testing.assert_array_equal(
            source.data.signals.values, target.data.signals.values
        )


def test_selected_master_metadata_is_distinct_from_source_header():
    """A window has its own frame count and start time, not source fields."""
    parts = wfdb.read_segments(
        VARIABLE,
        layout="uniform",
        start=25735,
        stop=25750,
        channel_names=["ABP", "II"],
    )

    assert isinstance(parts.metadata, wfdb.SegmentedRecordMetadata)
    assert parts.metadata.n_frames == 15
    assert parts.metadata.n_signals == 2
    assert parts.metadata.channel_names == ("ABP", "II")
    assert parts.metadata.signal_layout == "uniform"
    assert parts.metadata.base_datetime == (
        parts.source_header.base_datetime
        + datetime.timedelta(seconds=25735 / parts.metadata.fs)
    )
    assert parts.source_header.n_frames != parts.metadata.n_frames


def test_selected_master_counter_starts_at_selected_frame(tmp_path):
    """Counter ticks in a window are relative to its first selected frame."""
    wfdb.write_signals(
        tmp_path / "segment",
        np.arange(4, dtype=float).reshape(4, 1),
        fs=100,
        kind="physical",
        formats="16",
        channel_names=["I"],
        units=["mV"],
    )
    (tmp_path / "master.hea").write_text("master/1 1 100/25(10) 4\nsegment 4\n")

    parts = wfdb.read_segments(tmp_path / "master", layout="uniform", start=2, stop=4)

    assert parts.metadata.counter_frequency == 25
    assert parts.metadata.base_counter == 10.5
    assert parts.source_header.base_counter == 10


def test_replace_segment_validates_fixed_layout_and_keeps_original():
    """An edited segment can be installed without changing the source view."""
    parts = wfdb.read_segments(
        FIXED, layout="uniform", start=74996, stop=75004, channels=[3, 0]
    )
    original = parts.segments[0].data
    replacement = original.with_values(original.signals.values + 1)

    edited = parts.with_segment(0, replacement)

    assert edited.segments[0].data is replacement
    assert parts.segments[0].data is original
    np.testing.assert_array_equal(
        edited.segments[0].data.signals.values, original.signals.values + 1
    )
    with pytest.raises(ValueError, match="frame count"):
        parts.with_segment(0, original.select(stop=3))
    with pytest.raises(ValueError, match="signal kind"):
        parts.with_segment(0, original.to_digital())
    expanded = wfdb.read_segments(
        FIXED, layout="expanded", start=74996, stop=75004, channels=[3, 0]
    )
    with pytest.raises(ValueError, match="signal layout"):
        parts.with_segment(0, expanded.segments[0].data)
    different_fs = wfdb.read_record(
        "sample-data/100", layout="uniform", stop=4, channels=[0, 1]
    )
    with pytest.raises(ValueError, match="sampling frequency"):
        parts.with_segment(0, different_fs)
    with pytest.raises(ValueError, match="channels must match master"):
        parts.with_segment(0, original.with_channels(names=["renamed", "other"]))


def test_replace_variable_segment_allows_master_subset_but_not_other_names():
    """Variable-layout segments keep their own selected channel subset."""
    parts = wfdb.read_segments(
        VARIABLE,
        layout="expanded",
        start=25735,
        stop=25750,
        channel_names=["ABP", "II"],
    )
    assert parts.segments[0].data is None
    with pytest.raises(ValueError, match="gap"):
        parts.with_segment(0, parts.segments[1].data)

    replacement = parts.segments[1].data.with_channels(names=["ABP"])
    edited = parts.with_segment(1, replacement)
    assert edited.segments[1].data.metadata.signals[0].name == "ABP"
    with pytest.raises(ValueError, match="must be in master"):
        parts.with_segment(1, parts.segments[1].data.with_channels(names=["unknown"]))


def test_shift_segmented_time_keeps_source_provenance():
    """Master and stated segment times move together; source stays intact."""
    parts = wfdb.read_segments(VARIABLE, layout="uniform", start=25735, stop=25750)
    delta = datetime.timedelta(days=2, hours=3, microseconds=123)

    shifted = parts.shift_time(delta)

    assert shifted.metadata.base_datetime == parts.metadata.base_datetime + delta
    assert shifted.source_header is parts.source_header
    assert shifted.source_selection == parts.source_selection
    for original, edited in zip(parts.segments, shifted.segments):
        if original.data is not None and original.data.metadata.base_time is not None:
            assert edited.data.metadata.base_time != original.data.metadata.base_time
            assert edited.data.source_header == original.data.source_header


@pytest.mark.parametrize("filename", ["fixed_uniform.pkl", "variable_expanded.pkl"])
def test_v6_segmented_pickles_restore_selected_metadata(filename):
    """Previously saved segmented reads remain usable after metadata was added."""
    plt = pytest.importorskip("matplotlib.pyplot")
    with (OLD_PICKLES / filename).open("rb") as source:
        parts = pickle.load(source)

    assert parts.n_frames == parts.source_selection.stop - parts.source_selection.start
    assert parts.metadata.channel_names == tuple(
        parts.channel_header.signals[index].name
        for index in parts.source_selection.channels
    )
    fig = parts.plot(return_fig=True)
    assert fig is not None
    plt.close(fig)
    index = next(i for i, segment in enumerate(parts.segments) if segment.data)
    assert parts.with_segment(index, parts.segments[index].data).segments[index].data
    if parts.metadata.base_date is not None:
        shifted = parts.shift_time(datetime.timedelta(days=1))
        assert shifted.metadata.base_date != parts.metadata.base_date
    else:
        with pytest.raises(ValueError, match="date or time"):
            parts.shift_time(datetime.timedelta(days=1))


def test_replace_variable_expanded_segment_rejects_wrong_sample_rate(tmp_path):
    """A present channel must keep the layout header's samples per frame."""
    parts = wfdb.read_segments(
        VARIABLE,
        layout="expanded",
        start=25735,
        stop=25750,
        channel_names=["ABP", "II"],
    )
    segment = parts.segments[1]
    wfdb.write_signals(
        tmp_path / "wrong_spf",
        (np.arange(segment.n_frames * 2, dtype=float),),
        fs=parts.metadata.fs,
        kind="physical",
        formats="16",
        channel_names=["ABP"],
        units=["mmHg"],
        samples_per_frame=[2],
    )
    replacement = wfdb.read_record(tmp_path / "wrong_spf", layout="expanded")
    with pytest.raises(ValueError, match="samples per frame"):
        parts.with_segment(1, replacement)
