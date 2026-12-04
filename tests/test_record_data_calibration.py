"""Validated calibration edits on digital RecordData."""

import pickle
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

import wfdb
from wfdb.io._read_model import _metadata_for_view
from wfdb.io.signal_values import _from_read_model


def _digital_read(tmp_path):
    """Create two channels with distinct formats and a missing sample."""
    source = tmp_path / "source"
    values = np.ma.array(
        [[0, 1], [1, 2], [2, 3], [3, 4]],
        mask=[[False, False], [True, False], [False, False], [False, False]],
        dtype=np.int16,
    )
    wfdb.write_signals(
        source,
        values,
        fs=125,
        kind="digital",
        formats=["16", "212"],
        channel_names=["I", "II"],
        units=["mV", "mV"],
        adc_gain=[2, 4],
        baseline=[0, 1],
    )
    return wfdb.read_signals(source, kind="digital", layout="uniform")


def test_reinterpret_keeps_digital_values_and_changes_physical_scale(tmp_path):
    """Reinterpret changes metadata and conversion, but never source samples."""
    original = _digital_read(tmp_path)
    edited = original.with_calibration(
        adc_gain=[4, 8], baseline=[2, 3], mode="reinterpret"
    )
    np.testing.assert_array_equal(edited.signals.values, original.signals.values)
    np.testing.assert_array_equal(
        np.ma.getmaskarray(edited.signals.values),
        np.ma.getmaskarray(original.signals.values),
    )
    assert edited.metadata.signals[0].adc_gain == 4
    assert edited.metadata.signals[1].baseline == 3
    assert original.metadata.signals[0].adc_gain == 2
    assert edited.source_header == original.source_header
    assert edited.source_selection == original.source_selection
    assert not np.shares_memory(edited.signals.values, original.signals.values)
    assert edited.to_physical().signals.values[0, 0] == -0.5
    target = tmp_path / "reinterpret"
    edited.write(target)
    restored = wfdb.read_signals(target, kind="digital", layout="uniform")
    assert restored.metadata.signals == edited.metadata.signals
    np.testing.assert_array_equal(restored.signals.values, edited.signals.values)


def test_rescale_preserves_physical_values_up_to_adc_rounding(tmp_path):
    """A rescale uses nearest-even ADC rounding and preserves gaps."""
    original = _digital_read(tmp_path)
    edited = original.with_calibration(adc_gain=[1, 8], baseline=[1, 3], mode="rescale")
    expected = np.array([[1, 3], [0, 5], [2, 7], [2, 9]])
    mask = np.ma.getmaskarray(edited.signals.values)
    np.testing.assert_array_equal(edited.signals.values.data[~mask], expected[~mask])
    np.testing.assert_array_equal(mask, np.ma.getmaskarray(original.signals.values))
    assert edited.metadata.signals[0].adc_gain == 1
    assert edited.metadata.channels[0].storage.init_value is None
    assert edited.metadata.channels[0].storage.checksum is None
    assert original.metadata.signals[0].adc_gain == 2
    assert not np.shares_memory(edited.signals.values, original.signals.values)
    target = tmp_path / "rescale"
    wfdb.write_record(target, edited)
    restored = wfdb.read_signals(target, kind="digital", layout="uniform")
    np.testing.assert_array_equal(restored.signals.values, edited.signals.values)
    np.testing.assert_array_equal(np.ma.getmaskarray(restored.signals.values), mask)
    np.testing.assert_array_equal(
        restored.to_physical().signals.values,
        edited.to_physical().signals.values,
    )


@pytest.mark.parametrize("layout", ["uniform", "expanded"])
def test_rescale_preserves_loaded_integer_resolution(tmp_path, layout):
    """A requested int16 read remains int16 after a valid calibration edit."""
    _digital_read(tmp_path)
    read = wfdb.read_signals(
        tmp_path / "source", kind="digital", layout=layout, resolution=16
    )
    gains = [signal.adc_gain for signal in read.metadata.signals]
    baselines = [signal.baseline + 1 for signal in read.metadata.signals]
    edited = read.with_calibration(adc_gain=gains, baseline=baselines, mode="rescale")
    arrays = edited.signals.values if layout == "expanded" else (edited.signals.values,)
    assert all(array.dtype == np.dtype("int16") for array in arrays)


def test_rescale_rejects_samples_outside_loaded_resolution(tmp_path):
    """A value fitting format 24 cannot silently widen an int16 read."""
    path = tmp_path / "wide_format"
    wfdb.write_signals(
        path,
        np.array([[0], [1000]], dtype=np.int16),
        fs=125,
        kind="digital",
        formats="24",
        channel_names=["I"],
        units=["mV"],
        adc_gain=[1],
        baseline=[0],
        missing="none",
    )
    read = wfdb.read_signals(path, kind="digital", layout="uniform", resolution=32)
    read = read.with_values(np.array([[0], [1000]], dtype=np.int16), missing="none")
    with pytest.raises(ValueError, match="loaded int16 resolution"):
        read.with_calibration(adc_gain=[100], baseline=[0], mode="rescale")


def test_expanded_rescale_keeps_lengths_and_source_provenance():
    """Each expanded channel retains its own sample count."""
    original = wfdb.read_signals(
        "sample-data/test01_00s_frame", kind="digital", layout="expanded", stop=5
    )
    gain = [item.adc_gain for item in original.metadata.signals]
    baseline = [item.baseline + 1 for item in original.metadata.signals]
    edited = original.with_calibration(adc_gain=gain, baseline=baseline, mode="rescale")
    assert edited.source_header == original.source_header
    assert edited.source_selection == original.source_selection
    assert edited.signals.samples_per_frame == original.signals.samples_per_frame
    for old, new in zip(original.signals.values, edited.signals.values):
        np.testing.assert_array_equal(new, old + 1)


def test_rescale_requires_known_current_calibration(tmp_path):
    """Reinterpret can repair a missing gain, but rescale cannot infer one."""
    original = _digital_read(tmp_path)
    model = original._model
    signals = list(model.selected_header.signals)
    signals[0] = replace(signals[0], adc_gain=None)
    header = replace(model.selected_header, signals=tuple(signals))
    metadata = _metadata_for_view(
        header.record_fields, signals, header.comments, "digital", "uniform"
    )
    missing = _from_read_model(
        replace(model, selected_header=header, metadata=metadata)
    )
    with pytest.raises(ValueError, match="current adc_gain and baseline: 0"):
        missing.with_calibration(adc_gain=[2, 4], baseline=[0, 1], mode="rescale")
    repaired = missing.with_calibration(
        adc_gain=[2, 4], baseline=[0, 1], mode="reinterpret"
    )
    assert repaired.metadata.signals[0].adc_gain == 2


@pytest.mark.parametrize(
    "kwargs,message",
    [
        ({"adc_gain": [2]}, "adc_gain must contain one value"),
        ({"baseline": [0]}, "baseline must contain one value"),
        ({"adc_gain": [0, 4]}, r"adc_gain\[0\]"),
        ({"adc_gain": [-2, 4]}, r"adc_gain\[0\]"),
        ({"adc_gain": [np.inf, 4]}, r"adc_gain\[0\]"),
        ({"adc_gain": [True, 4]}, r"adc_gain\[0\]"),
        ({"baseline": [0.0, 1]}, r"baseline\[0\]"),
        ({"baseline": [True, 1]}, r"baseline\[0\]"),
        ({"baseline": [2**31, 1]}, r"baseline\[0\]"),
        ({"mode": "guess"}, "mode must be"),
    ],
)
def test_calibration_rejects_invalid_inputs(tmp_path, kwargs, message):
    """Invalid edits fail immediately and leave the source unchanged."""
    original = _digital_read(tmp_path)
    options = {"adc_gain": [2, 4], "baseline": [0, 1], "mode": "reinterpret"}
    options.update(kwargs)
    with pytest.raises(ValueError, match=message):
        original.with_calibration(**options)
    assert original.metadata.signals[0].adc_gain == 2


def test_calibration_rejects_physical_data(tmp_path):
    """Physical calibration belongs to the write options."""
    physical = _digital_read(tmp_path).to_physical()
    with pytest.raises(ValueError, match="write options for physical"):
        physical.with_calibration(adc_gain=[2, 4], baseline=[0, 1], mode="reinterpret")


def test_rescale_checks_marker_and_range_before_writing(tmp_path):
    """A new calibration cannot create unmasked markers or out-of-range data."""
    original = _digital_read(tmp_path)
    with pytest.raises(ValueError, match="missing marker"):
        original.with_calibration(adc_gain=[2, 4], baseline=[-32768, 1], mode="rescale")
    with pytest.raises(ValueError, match="valid range"):
        original.with_calibration(adc_gain=[100000, 4], baseline=[0, 1], mode="rescale")


def test_saved_517_read_can_change_calibration():
    """Old pickles can take a validated metadata edit without a new source."""
    path = Path(__file__).parent / "fixtures/signal_read_v5_17/digital_expanded.pkl"
    saved = pickle.loads(path.read_bytes())
    gains = [signal.adc_gain for signal in saved.metadata.signals]
    offsets = [signal.baseline for signal in saved.metadata.signals]
    edited = saved.with_calibration(
        adc_gain=gains, baseline=offsets, mode="reinterpret"
    )
    assert edited.metadata.signals == saved.metadata.signals
    assert edited.source_header is None
    rescaled = saved.with_calibration(adc_gain=gains, baseline=offsets, mode="rescale")
    for before, after in zip(saved.signals.values, rescaled.signals.values):
        np.testing.assert_array_equal(before, after)
