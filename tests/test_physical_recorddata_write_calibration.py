"""Explicit calibration when writing physical RecordData."""

import pickle
from pathlib import Path

import numpy as np
import pytest

import wfdb


def _physical_read(tmp_path):
    """Read a short physical view with two different storage formats."""
    source = tmp_path / "source"
    values = np.array([[0, 0], [0.5, 0.25], [1, 0.5], [np.nan, 0.75]], dtype=np.float64)
    wfdb.write_signals(
        source,
        values,
        fs=125,
        kind="physical",
        formats=["16", "212"],
        channel_names=["I", "II"],
        units=["mV", "mV"],
        adc_gain=[2, 4],
        baseline=[0, 1],
    )
    return wfdb.read_record(source, kind="physical", layout="uniform")


def _same_written_bytes(tmp_path, data, **options):
    """The function and method forms must write identical files."""
    method_dir = tmp_path / "method"
    function_dir = tmp_path / "function"
    method_dir.mkdir()
    function_dir.mkdir()
    assert data.write(method_dir / "copy", **options) is None
    assert wfdb.write_record(function_dir / "copy", data, **options) is None
    expected = {path.name: path.read_bytes() for path in method_dir.iterdir()}
    actual = {path.name: path.read_bytes() for path in function_dir.iterdir()}
    assert actual == expected
    return function_dir / "copy"


def test_physical_calibration_override_matches_explicit_adc(tmp_path):
    """Both writers use the requested gain and baseline without editing data."""
    read = _physical_read(tmp_path)
    original = read.signals.values.copy()
    target = _same_written_bytes(tmp_path, read, adc_gain=[4, 8], baseline=[2, 3])
    digital = wfdb.read_record(target, kind="digital", layout="uniform")
    expected = np.ma.array(
        [[2, 3], [4, 5], [6, 7], [0, 9]],
        mask=[[False, False], [False, False], [False, False], [True, False]],
    )
    np.testing.assert_array_equal(digital.signals.values, expected)
    np.testing.assert_array_equal(
        np.ma.getmaskarray(digital.signals.values), np.ma.getmaskarray(expected)
    )
    assert [item.adc_gain for item in digital.metadata.signals] == [4, 8]
    assert [item.baseline for item in digital.metadata.signals] == [2, 3]
    np.testing.assert_array_equal(read.signals.values, original)
    assert [item.adc_gain for item in read.metadata.signals] == [2, 4]
    assert digital.metadata.channels[0].storage.init_value == 2
    sample_sum = int(np.sum(digital.signals.values.data[:, 0]))
    assert digital.metadata.channels[0].storage.checksum == (
        (sample_sum + 32768) % 65536 - 32768
    )


def test_same_calibration_agrees_with_to_digital(tmp_path):
    """A physical conversion and an explicit write use the same ADC rule."""
    read = _physical_read(tmp_path)
    converted = read.to_digital()
    target = tmp_path / "same"
    read.write(target, adc_gain=[2, 4], baseline=[0, 1])
    written = wfdb.read_record(target, kind="digital", layout="uniform")
    np.testing.assert_array_equal(written.signals.values, converted.signals.values)
    np.testing.assert_array_equal(
        np.ma.getmaskarray(written.signals.values),
        np.ma.getmaskarray(converted.signals.values),
    )


@pytest.mark.parametrize("kind", ["physical", "digital"])
def test_format_override_refreshes_sample_declarations(tmp_path, kind):
    """Changing the marker format updates checksum and initial declarations."""
    physical = _physical_read(tmp_path)
    read = physical if kind == "physical" else physical.to_digital()
    target = tmp_path / f"format_{kind}"
    read.write(target, formats="24")
    written = wfdb.read_record(target, kind="digital", layout="uniform")
    for index, channel in enumerate(written.metadata.channels):
        values = written.signals.values[:, index]
        marker = -(2**23)
        encoded = values.data.copy()
        encoded[np.ma.getmaskarray(values)] = marker
        assert channel.storage.init_value == int(encoded[0])
        assert (channel.storage.checksum - int(np.sum(encoded))) % 65536 == 0


def test_expanded_physical_calibration_override(tmp_path):
    """Expanded channels retain their sample counts and use new calibration."""
    read = wfdb.read_record(
        "sample-data/test01_00s_frame", kind="physical", layout="expanded", stop=5
    )
    gains = [item.adc_gain for item in read.metadata.signals]
    baselines = [item.baseline + 1 for item in read.metadata.signals]
    target = _same_written_bytes(tmp_path, read, adc_gain=gains, baseline=baselines)
    written = wfdb.read_record(target, kind="digital", layout="expanded")
    for old, new, gain, baseline in zip(
        read.signals.values, written.signals.values, gains, baselines
    ):
        expected = np.rint(old * gain + baseline)
        np.testing.assert_array_equal(new, expected)


def test_flattened_physical_calibration_is_not_reinferred(tmp_path):
    """Explicit values survive the flattened-write preparation path."""
    read = wfdb.read_record(
        "sample-data/multi-segment/041s/041s",
        kind="physical",
        layout="uniform",
        start=10,
        stop=20,
    )
    gains = [item.adc_gain for item in read.metadata.signals]
    baselines = [item.baseline + 1 for item in read.metadata.signals]
    target = tmp_path / "flattened"
    read.write(target, adc_gain=gains, baseline=baselines)
    written = wfdb.read_record(target, kind="digital", layout="uniform")
    assert [item.adc_gain for item in written.metadata.signals] == gains
    assert [item.baseline for item in written.metadata.signals] == baselines


@pytest.mark.parametrize("layout", ["uniform", "expanded"])
@pytest.mark.parametrize("writer", ["function", "method"])
@pytest.mark.parametrize("formats", [None, "16"])
@pytest.mark.parametrize(
    "path,start,stop",
    [
        (
            "sample-data/multi-segment/s25047/s25047-2704-05-04-10-44",
            25000,
            55000,
        ),
        (
            "sample-data/multi-segment/s00001/s00001-2896-10-10-00-31",
            2225802,
            2225810,
        ),
    ],
)
def test_flattened_physical_write_with_incomplete_calibration(
    tmp_path, path, start, stop, formats, writer, layout
):
    """Writing a combined read derives one complete target calibration."""
    read = wfdb.read_record(
        path, kind="physical", layout=layout, start=start, stop=stop
    )
    assert any(
        (signal.adc_gain is None) != (signal.baseline is None)
        for signal in read.metadata.signals
    )
    original = (
        tuple(values.copy() for values in read.signals.values)
        if layout == "expanded"
        else read.signals.values.copy()
    )
    destination = tmp_path / "combined"
    if writer == "method":
        read.write(destination, formats=formats)
    else:
        wfdb.write_record(destination, read, formats=formats)
    restored = wfdb.read_record(destination, kind="physical", layout=layout)
    if formats is not None:
        assert [channel.storage.format for channel in restored.metadata.channels] == [
            formats
        ] * read.metadata.n_signals
    for before, after, signal in zip(
        original if layout == "expanded" else original.T,
        restored.signals.values if layout == "expanded" else restored.signals.values.T,
        restored.metadata.signals,
    ):
        np.testing.assert_array_equal(np.isnan(after), np.isnan(before))
        np.testing.assert_allclose(after, before, atol=0.5 / signal.adc_gain, rtol=0)
    for before, after in zip(
        original if layout == "expanded" else original.T,
        read.signals.values if layout == "expanded" else read.signals.values.T,
    ):
        np.testing.assert_array_equal(after, before)


def test_flattened_physical_write_uses_per_channel_formats(tmp_path):
    """Requested mixed formats survive flattened calibration and file naming."""
    read = wfdb.read_record(
        "sample-data/multi-segment/s25047/s25047-2704-05-04-10-44",
        kind="physical",
        layout="uniform",
        start=25000,
        stop=55000,
    )
    destination = tmp_path / "mixed"
    read.write(destination, formats=("16", "212", "24"))
    header = wfdb.read_header(destination)
    assert [signal.format for signal in header.signals] == ["16", "212", "24"]
    assert len({signal.file_name for signal in header.signals}) == 3


@pytest.mark.parametrize("layout", ["uniform", "expanded"])
def test_flattened_physical_write_preserves_complete_channels(tmp_path, layout):
    """Preserve ECG calibration and use the layout calibration for missing ABP."""
    read = wfdb.read_record(
        "sample-data/multi-segment/s25047/s25047-2704-05-04-10-44",
        kind="physical",
        layout=layout,
        start=30000,
        stop=31000,
        channel_names=["V", "ABP", "II"],
    )
    target = _same_written_bytes(tmp_path, read)
    header = wfdb.read_header(target)
    assert [signal.name for signal in header.signals] == ["V", "ABP", "II"]
    assert [signal.format for signal in header.signals] == ["80", "32", "80"]
    assert [signal.adc_gain for signal in header.signals] == [67, 1.25, 86]
    assert [signal.baseline for signal in header.signals] == [0, -100, 0]

    written = wfdb.read_record(target, kind="physical", layout=layout)
    np.testing.assert_array_equal(written.signals.values, read.signals.values)


def test_flattened_physical_write_uses_matching_layout_calibration(tmp_path):
    """Select calibration from the layout header across a segment boundary."""
    read = wfdb.read_record(
        "sample-data/multi-segment/s25047/s25047-2704-05-04-10-44",
        kind="physical",
        layout="uniform",
        start=54370,
        stop=54381,
        channel_names=["ABP", "V", "II"],
        force_channels=False,
    )
    assert read.source_selection.channels == (2, 1, 0)
    read = read.with_channels(names=["ECG-V", "ECG-II"])
    target = tmp_path / "combined"
    read.write(target)
    written = wfdb.read_record(target, kind="physical", layout="uniform")
    assert [signal.adc_gain for signal in written.metadata.signals] == [67, 86]
    assert all(channel.storage.format == "80" for channel in written.metadata.channels)
    np.testing.assert_allclose(
        written.signals.values, read.signals.values, rtol=0, atol=0.5 / 67
    )


def test_flattened_physical_write_records_actual_gain(tmp_path):
    """A zero gain in the layout must not hide the gain used to encode samples."""
    wfdb.write_signals(
        tmp_path / "part",
        np.array([[2], [2]], dtype=np.int16),
        fs=125,
        kind="digital",
        formats="16",
        channel_names=["I"],
        units=["mV"],
        adc_gain=[400],
        baseline=[0],
        missing="none",
    )
    (tmp_path / "layout.hea").write_text(
        "layout 2 125 0\n~ 0 0(0)/mV 16 0 0 0 0 I\n~ 0 1(0)/mmHg 16 0 0 0 0 ABP\n"
    )
    (tmp_path / "multi.hea").write_text("multi/2 2 125 2\nlayout 0\npart 2\n")
    read = wfdb.read_record(tmp_path / "multi", kind="physical", layout="uniform")
    target = tmp_path / "combined"
    read.write(target)
    assert wfdb.read_header(target).signals[0].adc_gain == 400
    written = wfdb.read_record(target, kind="physical", layout="uniform")
    np.testing.assert_array_equal(written.signals.values, read.signals.values)


def test_ambiguous_flattened_formats_need_explicit_choice(tmp_path):
    """Calibration cannot be silently replaced by inferred storage fields."""
    read = wfdb.read_record(
        "sample-data/multi-segment/s00001/s00001-2896-10-10-00-31",
        kind="physical",
        layout="uniform",
        start=2225802,
        stop=2225810,
    )
    destination = tmp_path / "ambiguous"
    with pytest.raises(ValueError, match="pass formats"):
        read.write(
            destination,
            adc_gain=[200] * read.metadata.n_signals,
            baseline=[0] * read.metadata.n_signals,
        )
    assert not destination.with_suffix(".hea").exists()
    read.write(
        destination,
        formats="16",
        adc_gain=[200] * read.metadata.n_signals,
        baseline=[0] * read.metadata.n_signals,
    )
    written = wfdb.read_record(destination, kind="digital", layout="uniform")
    assert all(signal.adc_gain == 200 for signal in written.metadata.signals)


@pytest.mark.parametrize(
    "options,message",
    [
        ({"adc_gain": [2, 4], "baseline": None}, "provided together"),
        ({"adc_gain": None, "baseline": [0, 1]}, "provided together"),
        ({"adc_gain": [2]}, "adc_gain must contain one"),
        ({"baseline": [0]}, "baseline must contain one"),
        ({"adc_gain": [0, 4]}, r"adc_gain\[0\]"),
        ({"adc_gain": [-2, 4]}, r"adc_gain\[0\]"),
        ({"adc_gain": [np.inf, 4]}, r"adc_gain\[0\]"),
        ({"adc_gain": [True, 4]}, r"adc_gain\[0\]"),
        ({"baseline": [0.5, 1]}, r"baseline\[0\]"),
        ({"baseline": [True, 1]}, r"baseline\[0\]"),
        ({"baseline": [2**31, 1]}, r"baseline\[0\]"),
    ],
)
def test_invalid_calibration_fails_before_files(tmp_path, options, message):
    """Incomplete or invalid options cannot leave output behind."""
    read = _physical_read(tmp_path)
    values = {"adc_gain": [2, 4], "baseline": [0, 1]}
    values.update(options)
    destination = tmp_path / "invalid"
    with pytest.raises(ValueError, match=message):
        wfdb.write_record(destination, read, **values)
    assert not destination.with_suffix(".hea").exists()


@pytest.mark.parametrize(
    "options,message",
    [
        ({"adc_gain": [2, 4], "baseline": [-32768, 1]}, "missing marker"),
        ({"adc_gain": [100000, 4], "baseline": [0, 1]}, "valid range"),
    ],
)
def test_unencodable_physical_values_fail_before_files(tmp_path, options, message):
    """The existing physical range checks run with explicit calibration."""
    read = _physical_read(tmp_path)
    destination = tmp_path / "unencodable"
    with pytest.raises(ValueError, match=message):
        read.write(destination, **options)
    assert not destination.with_suffix(".hea").exists()


def test_digital_and_mutable_record_reject_write_calibration(tmp_path):
    """Digital metadata edits and mutable Record fields have their own APIs."""
    physical = _physical_read(tmp_path)
    digital = physical.to_digital()
    with pytest.raises(ValueError, match="only to physical RecordData"):
        digital.write(tmp_path / "digital", adc_gain=[2, 4], baseline=[0, 1])
    with pytest.raises(TypeError, match="only to physical RecordData"):
        wfdb.write_record(
            tmp_path / "mutable",
            physical.to_legacy_record(),
            adc_gain=[2, 4],
            baseline=[0, 1],
        )
    assert not (tmp_path / "digital.hea").exists()
    assert not (tmp_path / "mutable.hea").exists()


def test_old_physical_pickle_accepts_write_calibration(tmp_path):
    """The options also work for a saved read predating the private model."""
    fixture = Path(__file__).parent / "fixtures/signal_read_v5_17/physical_uniform.pkl"
    read = pickle.loads(fixture.read_bytes())
    gain = [signal.adc_gain for signal in read.metadata.signals]
    baseline = [signal.baseline for signal in read.metadata.signals]
    target = tmp_path / "old_pickle"
    read.write(target, adc_gain=gain, baseline=baseline)
    restored = wfdb.read_record(target, kind="digital", layout="uniform")
    assert [signal.adc_gain for signal in restored.metadata.signals] == gain


@pytest.mark.parametrize("edit", ["partial", "select", "values"])
def test_missing_adc_fields_are_filled_for_derived_declarations(tmp_path, edit):
    """The n8 header can be written after selecting or editing its samples."""
    source = "sample-data/n8_evoked_raw_95_F1_R9"
    read = wfdb.read_record(source, kind="physical", layout="uniform", stop=100)
    if edit == "select":
        read = read.select(start=1, stop=100)
    elif edit == "values":
        read = read.with_values(read.signals.values.copy())
    destination = tmp_path / edit
    read.write(destination)
    header = wfdb.rdheader(str(destination))
    assert header.adc_res == [24, 24]
    assert header.adc_zero == [0, 0]
    assert read.source_header.signals[0].adc_res is None


def test_full_n8_write_accepts_explicit_format(tmp_path):
    """A full read with formats= can write a header lacking ADC declarations."""
    read = wfdb.read_record(
        "sample-data/n8_evoked_raw_95_F1_R9", kind="physical", layout="uniform"
    )
    destination = tmp_path / "full"
    read.write(destination, formats="32")
    header = wfdb.rdheader(str(destination))
    assert header.adc_res == [32, 32]
    assert header.adc_zero == [0, 0]


def test_legacy_partial_n8_write_fills_required_adc_fields(tmp_path):
    """The shared header writer also repairs a legacy partial write."""
    record = wfdb.rdrecord(
        "sample-data/n8_evoked_raw_95_F1_R9", physical=False, sampto=100
    )
    record.record_name = "legacy"
    record.file_name = ["legacy.dat"] * record.n_sig
    record.wrsamp(write_dir=str(tmp_path))
    header = wfdb.rdheader(str(tmp_path / "legacy"))
    assert header.adc_res == [24, 24]
    assert header.adc_zero == [0, 0]


def test_explicit_source_formats_do_not_change_bytes(tmp_path):
    """Repeating the source formats does not refresh otherwise unchanged data."""
    read = wfdb.read_record("sample-data/100", kind="digital", layout="uniform")
    implicit = tmp_path / "implicit"
    explicit = tmp_path / "explicit"
    implicit.mkdir()
    explicit.mkdir()
    read.write(implicit / "copy")
    read.write(explicit / "copy", formats=["212", "212"])
    assert {file.name: file.read_bytes() for file in implicit.iterdir()} == {
        file.name: file.read_bytes() for file in explicit.iterdir()
    }
