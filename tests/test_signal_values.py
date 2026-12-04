"""Tests for the opt-in explicit signal values API."""

import copy
import dataclasses
import pickle

import numpy as np
import pytest

import wfdb


@pytest.mark.parametrize("kind", ["physical", "digital"])
@pytest.mark.parametrize("layout", ["uniform", "expanded"])
def test_read_signals_matches_legacy(kind, layout):
    """The new representation preserves each existing read mode."""
    read = wfdb.read_signals(
        "sample-data/mixedsignals",
        start=10,
        stop=20,
        channels=[0, 3],
        kind=kind,
        layout=layout,
    )
    old = wfdb.rdrecord(
        "sample-data/mixedsignals",
        sampfrom=10,
        sampto=20,
        channels=[0, 3],
        physical=kind == "physical",
        smooth_frames=layout == "uniform",
    )
    assert read.metadata.n_frames == 10
    assert read.metadata.n_signals == 2
    assert read.signals.kind == kind
    assert read.metadata.loaded_forms == (f"{kind}_{layout}",)
    if layout == "uniform":
        assert isinstance(read.signals, wfdb.UniformSignals)
        assert read.signals.values.shape == (10, 2)
        np.testing.assert_array_equal(
            read.signals.values,
            old.p_signal if kind == "physical" else old.d_signal,
        )
    else:
        assert isinstance(read.signals, wfdb.ExpandedSignals)
        assert read.signals.samples_per_frame == (4, 2)
        assert [len(values) for values in read.signals.values] == [40, 20]
        expected = old.e_p_signal if kind == "physical" else old.e_d_signal
        for actual, original in zip(read.signals.values, expected):
            np.testing.assert_array_equal(actual, original)


@pytest.mark.parametrize(
    ("path", "samples_per_frame"),
    [("sample-data/100", 1), ("sample-data/mixedsignals", 4)],
)
@pytest.mark.parametrize("layout", ["uniform", "expanded"])
def test_one_channel_keeps_layout_shape(path, samples_per_frame, layout):
    """Selecting one channel does not change the result container type."""
    read = wfdb.read_signals(path, stop=4, channels=[0], layout=layout)
    if layout == "uniform":
        assert read.signals.values.shape == (4, 1)
        assert read.signals.values[:, 0].shape == (4,)
    else:
        assert isinstance(read.signals.values, tuple)
        assert len(read.signals.values) == 1
        assert read.signals.values[0].shape == (4 * samples_per_frame,)


@pytest.mark.parametrize("layout", ["uniform", "expanded"])
def test_conversion_returns_another_view(layout):
    """A converted view has one form and does not alter the source."""
    digital = wfdb.read_signals(
        "sample-data/mixedsignals",
        stop=8,
        kind="digital",
        layout=layout,
    )
    original = (
        [values.copy() for values in digital.signals.values]
        if layout == "expanded"
        else digital.signals.values.copy()
    )
    physical = digital.to_physical()
    restored = physical.to_digital()
    assert digital.signals.kind == "digital"
    assert physical.signals.kind == "physical"
    assert restored.signals.kind == "digital"
    assert physical.metadata.loaded_forms == (f"physical_{layout}",)
    if layout == "expanded":
        for before, after, roundtrip in zip(
            original, digital.signals.values, restored.signals.values
        ):
            np.testing.assert_array_equal(after, before)
            np.testing.assert_array_equal(roundtrip, before)
    else:
        np.testing.assert_array_equal(digital.signals.values, original)
        np.testing.assert_array_equal(restored.signals.values, original)


@pytest.mark.parametrize("kind", ["physical", "digital"])
@pytest.mark.parametrize("layout", ["uniform", "expanded"])
def test_same_kind_conversion_copies_values(kind, layout):
    """Calling a converter twice never aliases the caller's signal arrays."""
    read = wfdb.read_signals("sample-data/100", stop=3, kind=kind, layout=layout)
    converted = read.to_physical() if kind == "physical" else read.to_digital()
    assert converted is not read
    assert converted.signals is not read.signals
    originals = read.signals.values if layout == "expanded" else (read.signals.values,)
    copies = (
        converted.signals.values
        if layout == "expanded"
        else (converted.signals.values,)
    )
    for original, copied in zip(originals, copies):
        np.testing.assert_array_equal(copied, original)
        assert not np.shares_memory(copied, original)
    previous = originals[0][0].copy()
    copies[0][0] += 1
    np.testing.assert_array_equal(originals[0][0], previous)


def test_same_kind_physical_resolution():
    """A physical-to-physical call validates and applies its float width."""
    read = wfdb.read_signals("sample-data/100", layout="uniform", stop=3, resolution=64)
    converted = read.to_physical(resolution=32)
    assert converted.signals.values.dtype == np.float32
    assert read.signals.values.dtype == np.float64
    assert not np.shares_memory(converted.signals.values, read.signals.values)
    with pytest.raises(ValueError, match="resolution"):
        read.to_physical(resolution=8)


def test_expanded_digital_write_roundtrip(tmp_path):
    """The new view can use the existing writer without dropping samples."""
    read = wfdb.read_signals(
        "sample-data/mixedsignals", stop=8, kind="digital", layout="expanded"
    )
    writable = read.to_legacy_record()
    writable.record_name = "copied"
    writable.file_name = ["copy4.dat"] * 3 + ["copy2.dat"] * 2 + ["copy1.dat"]
    writable.wrsamp(expanded=True, write_dir=str(tmp_path))
    reread = wfdb.read_signals(
        str(tmp_path / "copied"), kind="digital", layout="expanded"
    )
    assert reread.signals.samples_per_frame == read.signals.samples_per_frame
    for original, copied in zip(read.signals.values, reread.signals.values):
        np.testing.assert_array_equal(copied, original)


def test_archive_read_and_write_roundtrip(tmp_path):
    """The new view accepts an archive and writes through the legacy bridge."""
    read = wfdb.read_signals(
        "sample-data/100", layout="uniform", stop=20, kind="digital"
    )
    archive_path = tmp_path / "100.wfdb"
    read.to_legacy_record().wrsamp(wfdb_archive=str(archive_path))
    reread = wfdb.read_signals(str(archive_path), layout="uniform", kind="digital")
    np.testing.assert_array_equal(reread.signals.values, read.signals.values)


def test_flattened_multi_segment_source():
    """A combined read keeps the selected view and its segment provenance."""
    read = wfdb.read_signals(
        "sample-data/multi-segment/041s/041s",
        layout="uniform",
        stop=10,
        kind="digital",
    )
    assert isinstance(read.signals, wfdb.UniformSignals)
    assert read.metadata.n_frames == 10
    assert read.signals.values.shape == (10, read.metadata.n_signals)
    assert [
        (source.name, source.start, source.stop) for source in read.source_segments
    ] == [("041s01", 0, 10)]


def test_missing_conversion_calibration_names_channels():
    """A mixed-layout view explains why physical values cannot be encoded."""
    read = wfdb.read_signals(
        "sample-data/multi-segment/p000878/p000878-2137-10-26-16-57",
        layout="uniform",
        stop=7500,
    )
    with pytest.raises(ValueError, match=r"2 \(V\): fmt, adc_gain, baseline") as error:
        read.to_digital()
    assert "3 (ABP): fmt, adc_gain, baseline" in str(error.value)


def test_resolution_and_private_construction():
    """The bit count has a clear name, and incomplete results cannot be made."""
    physical = wfdb.read_signals(
        "sample-data/100", layout="uniform", stop=3, resolution=32
    )
    digital = wfdb.read_signals(
        "sample-data/100", layout="uniform", stop=3, kind="digital", resolution=16
    )
    assert physical.signals.values.dtype == np.float32
    assert digital.signals.values.dtype == np.int16
    assert digital.to_physical(resolution=32).signals.values.dtype == np.float32
    with pytest.raises(ValueError, match="resolution"):
        wfdb.read_signals("sample-data/100", layout="uniform", resolution="float32")
    with pytest.raises(TypeError, match="returned by read_signals"):
        wfdb.RecordData(physical.signals, physical.metadata)


def test_hidden_record_is_not_a_dataclass_field():
    """Introspection excludes the conversion record while copies keep it."""
    read = wfdb.read_signals("sample-data/100", layout="uniform", stop=3)
    assert "_record" not in {field.name for field in dataclasses.fields(read)}
    assert "_record" not in dataclasses.asdict(read)
    with pytest.raises(TypeError, match="returned by read_signals"):
        dataclasses.replace(read, metadata=read.metadata)
    copied = copy.deepcopy(read)
    np.testing.assert_array_equal(
        copied.to_digital().signals.values, read.to_digital().signals.values
    )
    restored = pickle.loads(pickle.dumps(read))
    np.testing.assert_array_equal(
        restored.to_digital().signals.values, read.to_digital().signals.values
    )


def test_conversion_does_not_share_record_lists():
    """Changing converted calibration cannot affect the original conversion."""
    read = wfdb.read_signals("sample-data/100", layout="uniform", stop=3)
    converted = read.to_digital()
    original_gain = read._record.adc_gain[0]
    converted._record.adc_gain[0] *= 2
    assert read._record.adc_gain[0] == original_gain
    np.testing.assert_array_equal(
        read.to_digital().signals.values, converted.signals.values
    )


def test_invalid_modes():
    """Reject unsupported modes before opening a file."""
    with pytest.raises(ValueError, match="kind"):
        wfdb.read_signals("missing", layout="uniform", kind="other")
    with pytest.raises(ValueError, match="layout"):
        wfdb.read_signals("missing", layout="other")
    with pytest.raises(ValueError, match="channels must not be empty"):
        wfdb.read_signals("sample-data/100", layout="uniform", channels=[])
    with pytest.raises(TypeError, match="required keyword-only argument: 'layout'"):
        wfdb.read_signals("sample-data/100")
