"""Check direct multi-segment reads and legacy projection boundaries."""

import copy
import pickle
import shutil

import numpy as np
import pytest

import wfdb
from tests._legacy_reader import read_mutable_record
from wfdb.io import record as record_module
from wfdb.io import signal_values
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
        record.convert_dtype(False, 64, not expanded)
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
def test_mismatched_digital_calibration_names_channel_and_field(layout):
    """A variable-layout digital read identifies its conflicting calibration."""
    path = "sample-data/multi-segment/s00001/s00001-2896-10-10-00-31"
    with pytest.raises(
        ValueError,
        match=r"channel 'MCL1' has different adc_gain across segments "
        r"\(26\.0 and 66\.0\)",
    ):
        wfdb.read_record(
            path,
            kind="digital",
            layout=layout,
            start=2225802,
            stop=2225810,
        )
