"""Check direct multi-segment reads and legacy projection boundaries."""

import copy
import gc
import pickle
import shutil
import weakref

import numpy as np
import pytest

import wfdb
from tests._legacy_reader import read_mutable_record
from wfdb.io import _multi_read_model, signal_values
from wfdb.io import record as record_module
from wfdb.io.archive import create_archive


def _record_view(path, kind, layout, options):
    """Build a compatibility view for the legacy Record projection test."""
    expanded = layout == "expanded"
    record = read_mutable_record(
        path,
        kind=kind,
        layout=layout,
        combine_segments=kind == "physical",
        **options,
    )
    mask = None
    if kind == "digital":
        segmented = record
        record = segmented.multi_to_single(
            physical=False, return_res=64, expanded=expanded
        )
        record._convert_dtype(False, 64, not expanded)
        record._read_source = segmented._read_source
        mask = record_module._digital_missing_mask(record, expanded, segmented)
    return signal_values._from_record(record, kind, expanded, mask=mask)


def _assert_same_values(actual, expected):
    arrays = actual.signals.values
    reference = expected.signals.values
    arrays = arrays if isinstance(arrays, tuple) else (arrays,)
    reference = reference if isinstance(reference, tuple) else (reference,)
    assert len(arrays) == len(reference)
    for new, old in zip(arrays, reference):
        assert new.dtype == old.dtype
        np.testing.assert_array_equal(new, old)
        np.testing.assert_array_equal(np.ma.getmaskarray(new), np.ma.getmaskarray(old))


def test_direct_multi_read_creates_no_record(monkeypatch):
    """Normal multi-segment reads never build Record or MultiRecord."""

    def fail(*_args, **_kwargs):
        raise AssertionError("Record adapter created during read")

    monkeypatch.setattr(record_module, "_record_from_header_fields", fail)
    read = wfdb.read_record(
        "sample-data/multi-segment/fixed1/v102s",
        kind="digital",
        layout="uniform",
        start=74996,
        stop=75004,
    )
    assert read.signals.values.shape == (8, 4)


@pytest.mark.parametrize("kind", ["physical", "digital"])
@pytest.mark.parametrize("layout", ["uniform", "expanded"])
def test_multi_read_releases_segment_before_reading_next(monkeypatch, kind, layout):
    """A channel view must not keep the previous segment's samples alive."""
    read_segment = _multi_read_model.read_single_segment
    previous = []
    ranges = []

    def track(header, **options):
        if any(ref() is not None for ref in previous):
            gc.collect()
        assert all(ref() is None for ref in previous)
        model = read_segment(header, **options)
        arrays = model.values if model.expanded else (model.values,)
        previous[:] = [weakref.ref(array) for array in arrays]
        ranges.append((options["start"], options["stop"]))
        return model

    monkeypatch.setattr(_multi_read_model, "read_single_segment", track)
    read = wfdb.read_record(
        "sample-data/multi-segment/fixed1/v102s",
        kind=kind,
        layout=layout,
        start=74996,
        stop=150004,
        channels=[3, 0],
    )
    assert ranges == [(0, 75000), (74996, 75000), (0, 4)]
    assert [part.name for part in read.source_segments] == [
        "v102s_1",
        "v102s_2",
        "v102s_3",
    ]


def test_multi_read_larger_second_segment_with_different_channels():
    """Keep the requested order when a channel first appears in a later segment."""
    root = "sample-data/multi-segment/p000878/"
    read = wfdb.read_record(
        root + "p000878-2137-10-26-16-57",
        kind="digital",
        layout="uniform",
        start=5748,
        stop=7500,
        channels=[1, 2, 0],
        force_channels=False,
    )
    # The first two frames have only PLETH. V is absent from both segments.
    assert [s.name for s in read.metadata.signals] == ["II", "PLETH"]
    values = read.signals.values
    assert np.ma.getmaskarray(values[:2, 0]).all()
    assert not np.ma.getmaskarray(values[:2, 1]).any()
    np.testing.assert_array_equal(values[:2, 1], [4, 4])
    second = wfdb.read_record(root + "3269321_0002", kind="digital", layout="uniform")
    expected = second.signals.values
    np.testing.assert_array_equal(values[2:], expected)
    np.testing.assert_array_equal(
        np.ma.getmaskarray(values[2:]), np.ma.getmaskarray(expected)
    )


def test_multi_read_copy_and_pickle_preserve_provenance():
    """Copies keep decoded values and the selected source description."""
    read = wfdb.read_record(
        "sample-data/multi-segment/fixed1/v102s",
        kind="digital",
        layout="uniform",
        start=74996,
        stop=75004,
        channels=[3, 0],
    )
    for restored in (
        copy.copy(read),
        copy.deepcopy(read),
        pickle.loads(pickle.dumps(read)),
    ):
        _assert_same_values(restored, read)
        assert restored.metadata == read.metadata
        assert restored.source_header == read.source_header
        assert restored.source_selection == read.source_selection
        assert restored.source_segments == read.source_segments


def test_multi_segment_archive_uses_direct_reader(tmp_path):
    """The same segment assembly works inside a local .wfdb archive."""
    root = "sample-data/multi-segment/fixed1"
    files = [f"{root}/v102s.hea"]
    for name in ("v102s_1", "v102s_2", "v102s_3"):
        files.append(f"{root}/{name}.hea")
    files.append(f"{root}/v102s.dat")
    archive = tmp_path / "v102s.wfdb"
    create_archive(files, archive)
    options = {"kind": "digital", "layout": "uniform", "stop": 8}
    expected = wfdb.read_record(f"{root}/v102s", **options)
    actual = wfdb.read_record(archive, **options)
    _assert_same_values(actual, expected)
    assert actual.metadata == expected.metadata


@pytest.mark.parametrize("alignment", ["aligned", "raw"])
@pytest.mark.parametrize("layout", ["uniform", "expanded"])
def test_skewed_segment_matches_record_path(tmp_path, alignment, layout):
    """Flattening a skewed segment applies skew only once."""
    for name in ("test01_00s_skew.hea", "test01_00s.dat"):
        shutil.copy(f"sample-data/{name}", tmp_path)
    segment = wfdb.read_header("sample-data/test01_00s_skew")
    (tmp_path / "multi.hea").write_text(
        f"multi/1 {segment.n_signals} {segment.fs:g} {segment.n_frames}\n"
        f"test01_00s_skew {segment.n_frames}\n"
    )
    options = {"stop": 8, "signal_alignment": alignment}
    old = _record_view(tmp_path / "multi", "digital", layout, options)
    new = wfdb.read_record(tmp_path / "multi", kind="digital", layout=layout, **options)
    _assert_same_values(new, old)
    assert new.source_selection == old.source_selection


def _fixed_record_with_gap(tmp_path, gap_first):
    """Write a short format 16 segment and a fixed-layout master with a gap."""
    wfdb.write_signals(
        tmp_path / "part",
        np.arange(4, dtype="int16").reshape(-1, 1),
        fs=125,
        kind="digital",
        formats="16",
        channel_names=("I",),
        units=("mV",),
        adc_gain=(200.0,),
        baseline=(0,),
        missing="none",
    )
    lines = ["~ 4", "part 4"] if gap_first else ["part 4", "~ 4"]
    (tmp_path / "multi.hea").write_text("multi/2 1 125 8\n" + "\n".join(lines) + "\n")
    return tmp_path / "multi"


@pytest.mark.parametrize("gap_first", [True, False])
@pytest.mark.parametrize("layout", ["uniform", "expanded"])
def test_fixed_layout_gap_across_and_inside(tmp_path, gap_first, layout):
    """A fixed-layout gap stays missing with or without loaded data nearby."""
    path = _fixed_record_with_gap(tmp_path, gap_first)
    digital = wfdb.read_record(path, kind="digital", layout=layout)
    values = (
        digital.signals.values if layout == "uniform" else digital.signals.values[0]
    )
    expected_mask = [True] * 4 + [False] * 4 if gap_first else [False] * 4 + [True] * 4
    np.testing.assert_array_equal(np.ma.getmaskarray(values).ravel(), expected_mask)
    expected_names = ["~", "part"] if gap_first else ["part", "~"]
    assert [item.name for item in digital.source_segments] == expected_names
    assert digital.source_signal_header.record_name == "part"
    physical = digital.to_physical()
    physical_values = (
        physical.signals.values if layout == "uniform" else physical.signals.values[0]
    )
    np.testing.assert_array_equal(np.isnan(physical_values).ravel(), expected_mask)
    direct_physical = wfdb.read_record(path, kind="physical", layout=layout)
    direct_values = (
        direct_physical.signals.values
        if layout == "uniform"
        else direct_physical.signals.values[0]
    )
    np.testing.assert_array_equal(np.isnan(direct_values).ravel(), expected_mask)
    converted = direct_physical.to_digital()
    converted_values = (
        converted.signals.values if layout == "uniform" else converted.signals.values[0]
    )
    np.testing.assert_array_equal(converted_values, values)
    assert digital.to_legacy_record().layout == "fixed"

    destination = tmp_path / "copy"
    digital.write(destination)
    restored = wfdb.read_record(destination, kind="digital", layout=layout)
    restored_values = (
        restored.signals.values if layout == "uniform" else restored.signals.values[0]
    )
    np.testing.assert_array_equal(
        np.ma.getmaskarray(restored_values).ravel(), expected_mask
    )
    np.testing.assert_array_equal(restored_values.compressed(), values.compressed())

    gap_start = 0 if gap_first else 4
    inside = wfdb.read_record(
        path, kind="digital", layout=layout, start=gap_start + 1, stop=gap_start + 3
    )
    inside_values = (
        inside.signals.values if layout == "uniform" else inside.signals.values[0]
    )
    assert np.all(np.ma.getmaskarray(inside_values))
    assert inside.source_signal_header.record_name == "part"


def test_fixed_layout_all_gap_has_clear_error(tmp_path):
    """A fixed-layout master with no signal header cannot define channels."""
    (tmp_path / "empty.hea").write_text("empty/2 1 125 8\n~ 4\n~ 4\n")
    with pytest.raises(ValueError, match="no signal-bearing segment"):
        wfdb.read_record(tmp_path / "empty", kind="digital", layout="uniform")


@pytest.mark.parametrize("kind", ["physical", "digital"])
@pytest.mark.parametrize("layout", ["uniform", "expanded"])
def test_empty_selection_has_clear_error(capsys, kind, layout):
    """A selection with no present channels fails without printing."""
    path = "sample-data/multi-segment/p000878/p000878-2137-10-26-16-57"
    with pytest.raises(ValueError, match="No selected channels are present"):
        wfdb.read_record(
            path,
            kind=kind,
            layout=layout,
            stop=5,
            force_channels=False,
        )
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize("layout", ["uniform", "expanded"])
def test_variable_digital_calibration_matches_layout(layout):
    """Each segment's digital values use the layout calibration."""
    path = "sample-data/multi-segment/s00001/s00001-2896-10-10-00-31"
    read = wfdb.read_record(
        path, kind="digital", layout=layout, start=2225802, stop=2225810
    )
    values = read.signals.values
    channel = values[:, 2] if layout == "uniform" else values[2]
    np.testing.assert_array_equal(channel, [38, 28, 19, 14, 4, 0, 0, -4])
    assert read.metadata.signals[2].adc_gain == 122
    assert read.metadata.signals[2].baseline == 0
    converted = read.to_physical().signals.values
    physical = wfdb.read_record(
        path, kind="physical", layout=layout, start=2225802, stop=2225810
    ).signals.values
    converted_channel = converted[:, 2] if layout == "uniform" else converted[2]
    physical_channel = physical[:, 2] if layout == "uniform" else physical[2]
    np.testing.assert_allclose(converted_channel, physical_channel, atol=1 / 122)


def _variable_calibration_record(tmp_path, *, gain=3, baseline=1):
    """Make two short segments with different gains and one missing value."""
    for name, values, segment_gain, segment_baseline in (
        ("part1", [-1, 1, 2], 2, 0),
        ("part2", [0, 2, -32768], 6, 1),
    ):
        wfdb.write_signals(
            tmp_path / name,
            np.ma.array(
                np.array(values, dtype=np.int16).reshape(-1, 1),
                mask=np.array([value == -32768 for value in values]).reshape(-1, 1),
            ),
            fs=125,
            kind="digital",
            formats="16",
            channel_names=("I",),
            units=("mV",),
            adc_gain=(segment_gain,),
            baseline=(segment_baseline,),
        )
    (tmp_path / "layout.hea").write_text(
        f"layout 1 125 0\n~ 0 {gain}({baseline})/mV 16 0 0 0 0 I\n"
    )
    (tmp_path / "multi.hea").write_text("multi/3 1 125 6\nlayout 0\npart1 3\npart2 3\n")
    return tmp_path / "multi"


@pytest.mark.parametrize("layout", ["uniform", "expanded"])
def test_variable_digital_half_up_warning_and_mask(tmp_path, layout):
    """Half steps round up, and rescaling leaves missing samples masked."""
    path = _variable_calibration_record(tmp_path)
    with pytest.warns(RuntimeWarning, match="Loss of precision.*below 1"):
        read = wfdb.read_record(path, kind="digital", layout=layout)
    values = read.signals.values
    channel = values[:, 0] if layout == "uniform" else values[0]
    np.testing.assert_array_equal(channel.compressed(), [0, 3, 4, 1, 2])
    np.testing.assert_array_equal(
        np.ma.getmaskarray(channel), [False, False, False, False, False, True]
    )


def test_variable_digital_gap_and_segment_mask(tmp_path):
    """A missing segment and a missing sample retain separate mask positions."""
    path = _variable_calibration_record(tmp_path)
    (tmp_path / "multi.hea").write_text(
        "multi/4 1 125 8\nlayout 0\npart1 3\n~ 2\npart2 3\n"
    )
    with pytest.warns(RuntimeWarning, match="Loss of precision"):
        read = wfdb.read_record(path, kind="digital", layout="uniform")
    np.testing.assert_array_equal(
        np.ma.getmaskarray(read.signals.values[:, 0]),
        [False, False, False, True, True, False, False, True],
    )
    np.testing.assert_array_equal(
        read.signals.values[:, 0].compressed(), [0, 3, 4, 1, 2]
    )


def test_variable_digital_allows_storage_marker_in_combined_view(tmp_path):
    """A combined view has a mask, so a source-format marker can be valid."""
    path = _variable_calibration_record(tmp_path, gain=2, baseline=-32767)
    with pytest.warns(RuntimeWarning, match="Loss of precision"):
        read = wfdb.read_record(path, kind="digital", layout="uniform", resolution=16)
    values = read.signals.values[:, 0]
    assert values[0] == -32768
    assert not np.ma.getmaskarray(values)[0]
    assert np.ma.getmaskarray(values)[-1]


def test_variable_digital_rejects_resolution_overflow(tmp_path):
    """Rescaling fails when valid samples cannot fit the requested dtype."""
    path = _variable_calibration_record(tmp_path, gain=2, baseline=32768)
    with pytest.raises(ValueError, match="requested digital resolution 16"):
        wfdb.read_record(path, kind="digital", layout="uniform", resolution=16)


def test_variable_digital_can_exceed_segment_storage_format():
    """A combined view can hold values outside a segment's 8-bit format."""
    path = "sample-data/multi-segment/s00001/s00001-2896-10-10-00-31"
    read = wfdb.read_record(
        path, kind="digital", layout="uniform", start=10005, stop=10017
    )
    assert np.any(np.abs(read.signals.values[:, 0].compressed()) > 127)


def test_legacy_variable_digital_error_points_to_modern_reader():
    """Legacy flattening still refuses mixed gains with a useful error."""
    path = "sample-data/multi-segment/s00001/s00001-2896-10-10-00-31"
    with pytest.warns(DeprecationWarning):
        with pytest.raises(
            ValueError,
            match=r"channel 'MCL1'.*adc_gain.*26\.0 and 66\.0.*"
            r"read_record\(\.\.\., kind=\"digital\"\)",
        ):
            wfdb.rdrecord(
                path, physical=False, m2s=True, sampfrom=2225802, sampto=2225810
            )
