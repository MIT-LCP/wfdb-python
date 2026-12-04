"""Tests for writing new records from signal arrays."""

from datetime import date, time

import numpy as np
import pytest

import wfdb
from tests._legacy_reader import read_mutable_record


def _write(path, values, *, kind="digital", formats="16", **kwargs):
    """Write a two-channel test record with the required metadata."""
    return wfdb.write_signals(
        path,
        values,
        fs=125,
        kind=kind,
        formats=formats,
        channel_names=["I", "II"],
        units=["mV", "mV"],
        **kwargs,
    )


def test_digital_masked_round_trip_with_per_channel_formats(tmp_path):
    """Each channel uses its own missing marker without changing the input."""
    values = np.ma.array(
        [[1, 2], [99, 99], [3, 4]],
        mask=[[False, False], [True, True], [False, False]],
        dtype="int16",
    )
    original = values.copy()
    path = tmp_path / "mixed"
    assert (
        _write(
            path,
            values,
            formats=["16", "212"],
            adc_gain=[200.0, 200.0],
            baseline=[0, 0],
            base_date=date(2020, 2, 3),
            base_time=time(4, 5, 6),
            comments=["test"],
        )
        is None
    )
    assert (tmp_path / "mixed_0.dat").exists()
    assert (tmp_path / "mixed_1.dat").exists()
    read = wfdb.read_record(path, kind="digital", layout="uniform")
    np.testing.assert_array_equal(read.signals.values.mask, values.mask)
    np.testing.assert_array_equal(read.signals.values.compressed(), values.compressed())
    np.testing.assert_array_equal(values.data, original.data)
    np.testing.assert_array_equal(values.mask, original.mask)
    assert read.source_header.base_date == date(2020, 2, 3)


def test_expanded_masked_round_trip(tmp_path):
    """Expanded channels retain their samples per frame and missing positions."""
    values = (
        np.ma.array([1, 2, 3], mask=[0, 1, 0], dtype="int16"),
        np.ma.array([4, 5, 6, 7, 8, 9], mask=[0, 0, 0, 1, 0, 0], dtype="int16"),
    )
    path = tmp_path / "expanded"
    _write(
        path,
        values,
        formats=["16", "212"],
        samples_per_frame=[1, 2],
        adc_gain=[200.0, 200.0],
        baseline=[0, 0],
    )
    read = wfdb.read_record(path, kind="digital", layout="expanded")
    assert read.signals.samples_per_frame == (1, 2)
    for actual, expected in zip(read.signals.values, values, strict=True):
        np.testing.assert_array_equal(actual.mask, expected.mask)
        np.testing.assert_array_equal(actual.compressed(), expected.compressed())


def test_expanded_mixed_masked_and_plain_channels(tmp_path):
    """An explicit missing policy covers only plain expanded channels."""
    values = (
        np.ma.array([1, 2, 3], mask=[0, 1, 0], dtype="int16"),
        np.array([4, 5, 6], dtype="int16"),
    )
    path = tmp_path / "mixed_channels"
    _write(
        path,
        values,
        samples_per_frame=[1, 1],
        missing="none",
        adc_gain=[200.0, 200.0],
        baseline=[0, 0],
    )
    read = wfdb.read_record(path, kind="digital", layout="expanded")
    assert read.signals.values[0].mask.tolist() == [False, True, False]
    assert not np.any(np.ma.getmaskarray(read.signals.values[1]))


def test_physical_nan_round_trip(tmp_path):
    """Missing physical values stay missing when calibration is calculated."""
    values = np.array([[0.0, 1.0], [np.nan, 0.0], [0.5, np.nan]])
    original = values.copy()
    path = tmp_path / "physical"
    _write(path, values, kind="physical", formats="16")
    read = wfdb.read_record(path, kind="physical", layout="uniform")
    np.testing.assert_array_equal(np.isnan(read.signals.values), np.isnan(values))
    np.testing.assert_allclose(
        read.signals.values[~np.isnan(values)], values[~np.isnan(values)], atol=1e-4
    )
    np.testing.assert_array_equal(values, original)


def test_physical_with_per_channel_formats_uses_separate_files(tmp_path):
    """Different formats write separately and retain the chosen format."""
    values = np.array([[0.0, 1.0], [0.5, 0.0], [1.0, -1.0]])
    path = tmp_path / "physical_mixed"
    _write(path, values, kind="physical", formats=["16", "212"])
    assert (tmp_path / "physical_mixed_0.dat").exists()
    assert (tmp_path / "physical_mixed_1.dat").exists()
    record = read_mutable_record(path, kind="physical", layout="uniform")
    assert record.fmt == ["16", "212"]
    np.testing.assert_allclose(record.p_signal, values, atol=1e-3)


def test_physical_range_error_matches_signal_read_write(tmp_path):
    """Both modern writers reject the same edited physical value alike."""
    original = np.array([[0.0, 1.0], [0.5, 0.0]])
    gain = [1.0, 1.0]
    baseline = [0, 0]
    _write(
        tmp_path / "source",
        original,
        kind="physical",
        adc_gain=gain,
        baseline=baseline,
    )
    read = wfdb.read_record(tmp_path / "source", kind="physical", layout="uniform")
    read.signals.values[0, 0] = 1e6
    with pytest.raises(ValueError, match="valid range -32767 to 32767") as from_read:
        read.write(tmp_path / "from_read")
    with pytest.raises(ValueError, match="valid range -32767 to 32767") as from_array:
        _write(
            tmp_path / "from_array",
            read.signals.values,
            kind="physical",
            adc_gain=gain,
            baseline=baseline,
        )
    assert str(from_read.value) == str(from_array.value)
    assert not list(tmp_path.glob("from_read*"))
    assert not list(tmp_path.glob("from_array*"))


def test_local_archive_target(tmp_path):
    """The array writer accepts the same archive path as record writers."""
    path = tmp_path / "archive.wfdb"
    _write(
        path,
        np.array([[1, 2], [3, 4]], dtype="int16"),
        missing="none",
        adc_gain=[200.0, 200.0],
        baseline=[0, 0],
    )
    read = wfdb.read_record(path, kind="digital", layout="uniform")
    np.testing.assert_array_equal(read.signals.values, [[1, 2], [3, 4]])


def test_memory_cloud_target():
    """The path is passed through the existing cloud-capable writer."""
    path = "memory://write-signals/new"
    _write(
        path,
        np.array([[1, 2], [3, 4]], dtype="int16"),
        missing="none",
        adc_gain=[200.0, 200.0],
        baseline=[0, 0],
    )
    read = wfdb.read_record(path, kind="digital", layout="uniform")
    np.testing.assert_array_equal(read.signals.values, [[1, 2], [3, 4]])


@pytest.mark.parametrize(
    "values, kwargs, message",
    [
        (np.array([[1, 2]], dtype="int16"), {}, 'missing="none"'),
        (
            np.array([[-32768, 2]], dtype="int16"),
            {"missing": "none"},
            "missing marker",
        ),
        (
            np.array([[1, 3000]], dtype="int16"),
            {"missing": "none", "formats": ["16", "212"]},
            "valid range -2047 to 2047",
        ),
        (
            np.array([[np.inf, 2.0]]),
            {"kind": "physical"},
            "infinity",
        ),
        (
            np.array([[1, 2]], dtype="int16"),
            {"missing": "none", "channel_names": ["I", "I"]},
            "unique",
        ),
        (
            np.array([[1, 2]], dtype="int16"),
            {"missing": "none", "channel_names": ["I", ""]},
            "nonempty",
        ),
        (
            np.array([[-32768.0, 0.0]]),
            {"kind": "physical", "adc_gain": [1.0, 1.0], "baseline": [0, 0]},
            "missing marker",
        ),
        (
            np.array([[32768.0, 0.0]]),
            {"kind": "physical", "adc_gain": [1.0, 1.0], "baseline": [0, 0]},
            "valid range",
        ),
    ],
)
def test_validation_leaves_destination_empty(tmp_path, values, kwargs, message):
    """Invalid input never creates a header or signal file."""
    options = {"adc_gain": [200.0, 200.0], "baseline": [0, 0], **kwargs}
    kind = options.pop("kind", "digital")
    formats = options.pop("formats", "16")
    names = options.pop("channel_names", ["I", "II"])
    with pytest.raises(ValueError, match=message):
        wfdb.write_signals(
            tmp_path / "bad",
            values,
            fs=125,
            kind=kind,
            formats=formats,
            channel_names=names,
            units=["mV", "mV"],
            **options,
        )
    assert list(tmp_path.iterdir()) == []


def test_lost_mask_requires_explicit_missing_policy(tmp_path):
    """Passing np.asarray(masked_values) cannot silently drop a gap."""
    masked = np.ma.array([[1, 2], [3, 4]], mask=[[0, 0], [1, 0]])
    with pytest.raises(ValueError, match='missing="none"'):
        _write(
            tmp_path / "lost",
            np.asarray(masked),
            adc_gain=[200.0, 200.0],
            baseline=[0, 0],
        )
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    "values, samples_per_frame, message",
    [
        (np.zeros((2, 2)), [1, 1], "only for expanded"),
        ((np.zeros(4), np.zeros(3)), [2, 2], "multiple"),
        ((np.zeros(4), np.zeros(3)), [2, 1], "same frame count"),
    ],
)
def test_expanded_frame_validation(tmp_path, values, samples_per_frame, message):
    """Expanded arrays must define one common base frame count."""
    with pytest.raises(ValueError, match=message):
        _write(
            tmp_path / "invalid_frames",
            values,
            kind="physical",
            samples_per_frame=samples_per_frame,
        )
    assert list(tmp_path.iterdir()) == []


def test_flattened_mixed_format_read_keeps_mask(tmp_path):
    """A flattened read can be written with an explicit target format."""
    for name, fmt, data in (
        ("part16", "16", [1, 2, 3]),
        ("part212", "212", [4, 5, 6]),
    ):
        samples = np.ma.array(
            np.array(data, dtype="int16").reshape(-1, 1),
            mask=[[False], [True], [False]],
        )
        wfdb.write_signals(
            tmp_path / name,
            samples,
            fs=100,
            kind="digital",
            formats=fmt,
            channel_names=["I"],
            units=["mV"],
            adc_gain=[200.0],
            baseline=[0],
        )
    (tmp_path / "mixed.hea").write_text("mixed/2 1 100 6\npart16 3\npart212 3\n")
    source = wfdb.read_record(
        tmp_path / "mixed",
        kind="digital",
        layout="uniform",
    )
    values = source.signals.values
    names = [f"channel_{index}" for index in range(values.shape[1])]
    units = ["mV"] * values.shape[1]
    wfdb.write_signals(
        tmp_path / "flattened",
        values,
        fs=100,
        kind="digital",
        formats="32",
        channel_names=names,
        units=units,
        adc_gain=[200.0] * values.shape[1],
        baseline=[0] * values.shape[1],
    )
    read = wfdb.read_record(tmp_path / "flattened", kind="digital", layout="uniform")
    np.testing.assert_array_equal(
        np.ma.getmaskarray(read.signals.values), np.ma.getmaskarray(values)
    )
