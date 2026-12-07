"""Regression tests for masked digital signal reads and writes."""

import copy
import pickle

import numpy as np
import pandas as pd
import pytest
from scipy.signal import filtfilt

import wfdb
from tests._legacy_reader import read_mutable_record


@pytest.mark.parametrize("copy_method", [copy.copy, copy.deepcopy, pickle.loads])
def test_masked_digital_copy_preserves_missing(copy_method):
    """The mask survives common object-copy boundaries."""
    values = np.ma.array([1, -2048, 3], mask=[False, True, False])
    result = (
        copy_method(pickle.dumps(values))
        if copy_method is pickle.loads
        else copy_method(values)
    )
    np.testing.assert_array_equal(result.mask, values.mask)


def test_masked_digital_fill_and_no_missing_state():
    """Assigning a filled value clears its missing flag."""
    values = np.ma.array([1, -2048, 3], mask=[False, True, False])
    values[1] = 7
    assert values.mask.tolist() == [False, False, False]
    assert values[1] == 7
    assert np.ma.array([1, 2, 3], mask=np.ma.nomask).mask is np.ma.nomask


def test_numpy_and_scipy_drop_a_digital_mask():
    """A bare array must require an explicit missing policy on write."""
    values = np.ma.array(
        [1, -2048, 2, 3, 4, 5, 6, 7],
        mask=[False, True, False, False, False, False, False, False],
    )
    assert not isinstance(np.asarray(values), np.ma.MaskedArray)
    assert np.asarray(values)[1] == -2048
    assert not isinstance(values.data, np.ma.MaskedArray)
    assert np.mean(values) > 0
    assert np.mean(np.asarray(values)) < -100

    filtered = filtfilt([0.5, 0.5], [1], values.astype(float))
    assert not isinstance(filtered, np.ma.MaskedArray)
    assert np.max(np.abs(filtered)) > 100


def test_pandas_nullable_integer_preserves_a_mask():
    """Chunk conversion can show gaps without format-specific markers."""
    values = np.ma.array([1, -2048, 3], mask=[False, True, False])
    series = pd.Series(values, dtype="Int16")
    assert series.tolist() == [1, pd.NA, 3]
    chunks = [pd.Series(chunk, dtype="Int16") for chunk in (values[:2], values[2:])]
    assert pd.concat(chunks, ignore_index=True).tolist() == [1, pd.NA, 3]


def test_digital_read_without_gaps_has_no_mask_or_data_copy():
    """The usual read keeps its array storage and np.ma.nomask."""
    read = wfdb.read_record(
        "sample-data/100skew", stop=20, kind="digital", layout="uniform"
    )
    assert isinstance(read.signals.values, np.ma.MaskedArray)
    assert read.signals.values.mask is np.ma.nomask
    assert np.shares_memory(read.signals.values, read._record.d_signal)
    assert read.to_physical().to_digital().signals.values.mask is np.ma.nomask


@pytest.mark.parametrize("name", ["ECG", ""])
def test_mixed_formats_with_repeated_or_blank_channel_names(tmp_path, name):
    """Fixed-layout missing positions follow channel indices, not names."""
    record = wfdb.Record(
        record_name="source",
        n_sig=2,
        fs=100,
        sig_len=4,
        sig_name=["ECGA", "ECGB"],
        file_name=["first.dat", "second.dat"],
        units=["mV", "mV"],
        fmt=["16", "212"],
        adc_gain=[200.0, 200.0],
        baseline=[0, 0],
        d_signal=np.array([[1, 4], [2, -2048], [3, 6], [4, 7]], dtype="int16"),
    )
    wfdb.write_record(tmp_path / "source", record)
    header = tmp_path / "source.hea"
    header.write_text(header.read_text().replace("ECGA", name).replace("ECGB", name))

    read = wfdb.read_record(tmp_path / "source", kind="digital", layout="uniform")
    assert read.signals.values.mask[:, 0].tolist() == [False] * 4
    assert read.signals.values.mask[:, 1].tolist() == [False, True, False, False]
    selected = wfdb.read_record(
        tmp_path / "source", channels=[1], kind="digital", layout="uniform"
    )
    assert selected.signals.values.mask[:, 0].tolist() == [False, True, False, False]

    (tmp_path / "fixed.hea").write_text("fixed/2 2 100 8\nsource 4\nsource 4\n")
    combined = wfdb.read_record(tmp_path / "fixed", kind="digital", layout="uniform")
    assert combined.signals.values.mask[:, 0].tolist() == [False] * 8
    assert (
        combined.signals.values.mask[:, 1].tolist()
        == [
            False,
            True,
            False,
            False,
        ]
        * 2
    )
    selected_combined = wfdb.read_record(
        tmp_path / "fixed", channels=[1], kind="digital", layout="uniform"
    )
    assert (
        selected_combined.signals.values.mask[:, 0].tolist()
        == [
            False,
            True,
            False,
            False,
        ]
        * 2
    )
    reordered = wfdb.read_record(
        tmp_path / "fixed", channels=[1, 0], kind="digital", layout="uniform"
    )
    assert (
        reordered.signals.values.mask[:, 0].tolist()
        == [
            False,
            True,
            False,
            False,
        ]
        * 2
    )
    assert reordered.signals.values.mask[:, 1].tolist() == [False] * 8

    writable = combined.to_legacy_record()
    writable.sig_name = ["FIRST", "SECOND"]
    wfdb.write_record(tmp_path / "renamed", writable)
    written = wfdb.read_record(tmp_path / "renamed", kind="digital", layout="uniform")
    np.testing.assert_array_equal(
        np.ma.getmaskarray(written.signals.values),
        np.ma.getmaskarray(combined.signals.values),
    )


def test_multiframe_partial_gap_masks_the_uniform_frame(tmp_path):
    """One missing subsample makes its whole uniform frame missing."""
    record = wfdb.Record(
        record_name="multiframe",
        n_sig=1,
        fs=100,
        sig_len=2,
        sig_name=["I"],
        units=["mV"],
        fmt=["16"],
        samps_per_frame=[2],
        adc_gain=[200.0],
        baseline=[0],
        e_d_signal=[np.array([1, -32768, 3, 5], dtype="int16")],
    )
    wfdb.write_record(tmp_path / "multiframe", record, layout="expanded")
    uniform = wfdb.read_record(
        tmp_path / "multiframe", kind="digital", layout="uniform"
    )
    expanded = wfdb.read_record(
        tmp_path / "multiframe", kind="digital", layout="expanded"
    )
    assert uniform.signals.values.mask[:, 0].tolist() == [True, False]
    assert expanded.signals.values[0].mask.tolist() == [False, True, False, False]


def _write_mixed_segments(tmp_path):
    """Make a fixed-layout record with one format 16 and one 212 segment."""
    segments = []
    for name, fmt, samples in (
        ("part16", "16", [1, -32768, 3]),
        ("part212", "212", [4, -2048, 6]),
    ):
        segment = wfdb.Record(
            record_name=name,
            n_sig=1,
            fs=100,
            sig_len=3,
            sig_name=["I"],
            units=["mV"],
            fmt=[fmt],
            adc_gain=[200.0],
            baseline=[0],
            init_value=[samples[0]],
            checksum=[sum(samples)],
            d_signal=np.asarray(samples, dtype="int32").reshape(-1, 1),
        )
        segment.set_defaults()
        segments.append(segment)
    record = wfdb.MultiRecord(
        record_name="mixed",
        n_sig=1,
        fs=100,
        sig_len=6,
        seg_name=[segment.record_name for segment in segments],
        seg_len=[3, 3],
        segments=segments,
        layout="fixed",
    )
    record.wrsamp(write_dir=str(tmp_path))
    return tmp_path / "mixed"


def test_mixed_segment_formats_need_segment_scoped_missing_masks(tmp_path):
    """The same logical gap has different digital markers in each segment."""
    path = _write_mixed_segments(tmp_path)

    segmented = read_mutable_record(
        path,
        combine_segments=False,
        kind="digital",
        layout="uniform",
    )
    mask = np.concatenate(
        [
            segment.d_signal[:, 0] == wfdb.io._signal._digi_nan(segment.fmt[0])
            for segment in segmented.segments
        ]
    )
    assert mask.tolist() == [False, True, False, False, True, False]

    flattened = read_mutable_record(path, kind="digital", layout="uniform")
    assert flattened.d_signal.shape == (6, 1)
    assert flattened.source_segments is not None
    assert flattened.fmt == ["16"]
    assert flattened.d_signal[4, 0] == -2048
    # Looking for the flattened format's marker misses the second gap.
    assert (flattened.d_signal[:, 0] == -32768).tolist() != mask.tolist()
    masked = wfdb.read_record(path, kind="digital", layout="uniform")
    np.testing.assert_array_equal(masked.signals.values.mask[:, 0], mask)


@pytest.mark.parametrize("layout", ["uniform", "expanded"])
def test_mixed_segment_masked_read_writes_with_same_gaps(tmp_path, layout):
    """A flattened read preserves gaps from both source formats on write."""
    source = _write_mixed_segments(tmp_path)
    read = wfdb.read_record(source, kind="digital", layout=layout)
    destination = tmp_path / f"copy_{layout}"
    with pytest.raises(ValueError, match="formats for channel.*0"):
        read.write(destination)
    assert not list(tmp_path.glob(f"copy_{layout}*"))
    read.write(destination, formats="16")
    written = wfdb.read_record(destination, kind="digital", layout=layout)
    source_values = (
        read.signals.values[:, 0] if layout == "uniform" else read.signals.values[0]
    )
    written_values = (
        written.signals.values[:, 0]
        if layout == "uniform"
        else written.signals.values[0]
    )
    source_mask = np.ma.getmaskarray(source_values)
    np.testing.assert_array_equal(source_mask, np.ma.getmaskarray(written_values))
    np.testing.assert_array_equal(
        np.asarray(source_values)[~source_mask],
        np.asarray(written_values)[~source_mask],
    )


@pytest.mark.parametrize(
    ("start", "stop", "has_gap"),
    [(4000, 4500, False), (0, 4500, True)],
)
def test_variable_layout_uses_agreed_format_with_or_without_gaps(
    tmp_path, start, stop, has_gap
):
    """A channel's target format does not depend on its missing-sample mask."""
    source = "sample-data/multi-segment/s00001/s00001-2896-10-10-00-31"
    read = wfdb.read_record(
        source,
        start=start,
        stop=stop,
        channels=[0, 1],
        kind="digital",
        layout="uniform",
    )
    assert np.any(np.ma.getmaskarray(read.signals.values)) == has_gap
    destination = tmp_path / "copy"
    read.write(destination)
    written_header = wfdb.read_header(destination)
    assert [signal.format for signal in written_header.signals] == ["80", "80"]
    assert (tmp_path / "copy.dat").stat().st_size == (stop - start) * 2
    written = wfdb.read_record(destination, kind="digital", layout="uniform")
    np.testing.assert_array_equal(
        np.ma.getmaskarray(read.signals.values),
        np.ma.getmaskarray(written.signals.values),
    )


def test_variable_layout_requires_format_for_absent_channels(tmp_path):
    """A short selection cannot infer formats for never-present channels."""
    source = "sample-data/multi-segment/s00001/s00001-2896-10-10-00-31"
    read = wfdb.read_record(
        source,
        start=2225802,
        stop=2225806,
        kind="digital",
        layout="uniform",
    )
    with pytest.raises(ValueError, match=r"formats for channel\(s\) 0, 3"):
        read.write(tmp_path / "copy")
    assert not list(tmp_path.iterdir())
    read.write(tmp_path / "copy", formats="80")
    header = wfdb.read_header(tmp_path / "copy")
    assert [signal.format for signal in header.signals] == ["80"] * 4
    assert (tmp_path / "copy.dat").stat().st_size == 4 * 4


def test_signal_read_write_groups_explicit_channel_formats(tmp_path):
    """Different requested formats need separate output signal files."""
    source = "sample-data/multi-segment/s00001/s00001-2896-10-10-00-31"
    read = wfdb.read_record(
        source,
        start=4000,
        stop=4500,
        channels=[0, 1],
        kind="digital",
        layout="uniform",
    )
    read.write(tmp_path / "copy", formats=("16", "212"))
    header = wfdb.read_header(tmp_path / "copy")
    assert [signal.format for signal in header.signals] == ["16", "212"]
    assert header.signals[0].file_name != header.signals[1].file_name


@pytest.mark.parametrize(
    ("formats", "channels", "bad_value"),
    [
        ("999", [0], "channel 0: '999'"),
        ("abc", [0], "channel 0: 'abc'"),
        (["16", "999"], [0, 1], "channel 1: '999'"),
    ],
)
def test_signal_read_write_rejects_unknown_target_format(
    tmp_path, formats, channels, bad_value
):
    """An invalid format is reported before any output file is created."""
    read = wfdb.read_record(
        "sample-data/100",
        stop=10,
        channels=channels,
        kind="digital",
        layout="uniform",
    )
    with pytest.raises(ValueError, match=bad_value):
        read.write(tmp_path / "copy", formats=formats)
    assert not list(tmp_path.iterdir())


def test_digital_conversion_keeps_mixed_segment_missing(tmp_path):
    """Digital-to-physical conversion should retain every segment's gaps."""
    path = _write_mixed_segments(tmp_path)
    physical = wfdb.read_record(path, kind="physical", layout="uniform")
    converted = wfdb.read_record(path, kind="digital", layout="uniform").to_physical()
    assert np.isnan(physical.signals.values[4, 0])
    assert np.isnan(converted.signals.values[4, 0])
    digital_again = converted.to_digital()
    assert digital_again.signals.values.mask[:, 0].tolist() == [
        False,
        True,
        False,
        False,
        True,
        False,
    ]


@pytest.mark.parametrize("layout", ["uniform", "expanded"])
def test_mixed_format_mask_roundtrip_in_both_layouts(tmp_path, layout):
    """Writing a flattened view preserves masks across source formats."""
    path = _write_mixed_segments(tmp_path)
    source = wfdb.read_record(path, kind="digital", layout=layout)
    source.write(tmp_path / "copy", formats="16")
    written = wfdb.read_record(tmp_path / "copy", kind="digital", layout=layout)
    originals = (
        source.signals.values if layout == "expanded" else (source.signals.values,)
    )
    copies = (
        written.signals.values if layout == "expanded" else (written.signals.values,)
    )
    for before, after in zip(originals, copies):
        missing = np.ma.getmaskarray(before)
        np.testing.assert_array_equal(np.ma.getmaskarray(after), missing)
        np.testing.assert_array_equal(
            np.asarray(after)[~missing], np.asarray(before)[~missing]
        )


@pytest.mark.parametrize("mode", ["copy", "deepcopy", "pickle"])
def test_masked_read_survives_copy_and_write(tmp_path, mode):
    """A copied read retains the mask used by its writer."""
    path = _write_mixed_segments(tmp_path)
    source = wfdb.read_record(path, kind="digital", layout="uniform")
    copied = {
        "copy": lambda: copy.copy(source),
        "deepcopy": lambda: copy.deepcopy(source),
        "pickle": lambda: pickle.loads(pickle.dumps(source)),
    }[mode]()
    assert copied.signals.values.mask[:, 0].tolist() == [
        False,
        True,
        False,
        False,
        True,
        False,
    ]
    copied.write(tmp_path / f"copy_{mode}", formats="16")
    written = wfdb.read_record(
        tmp_path / f"copy_{mode}", kind="digital", layout="uniform"
    )
    assert written.signals.values.mask[:, 0].tolist() == [
        False,
        True,
        False,
        False,
        True,
        False,
    ]


@pytest.mark.parametrize("layout", ["uniform", "expanded"])
def test_variable_layout_masks_absent_channels_and_segment_gaps(tmp_path, layout):
    """Each channel uses the marker from the segment that contains it."""
    _write_mixed_segments(tmp_path)
    first = read_mutable_record(tmp_path / "part16", kind="digital", layout="uniform")
    second = read_mutable_record(tmp_path / "part212", kind="digital", layout="uniform")
    second.sig_name = ["II"]
    header = wfdb.Record(
        record_name="var_layout",
        n_sig=2,
        fs=100,
        sig_len=0,
        sig_name=["I", "II"],
        units=["mV", "mV"],
        fmt=["0", "0"],
        file_name=["~", "~"],
        adc_gain=[200.0, 200.0],
        baseline=[0, 0],
        init_value=[0, 0],
        checksum=[0, 0],
    )
    header.set_defaults()
    source = wfdb.MultiRecord(
        record_name="var",
        n_sig=2,
        fs=100,
        sig_len=6,
        seg_name=["var_layout", "part16", "part212"],
        seg_len=[0, 3, 3],
        segments=[header, first, second],
        layout="variable",
        sig_name=["I", "II"],
    )
    source.wrsamp(write_dir=str(tmp_path))

    read = wfdb.read_record(tmp_path / "var", kind="digital", layout=layout)
    expected = (
        [False, True, False, True, True, True],
        [True, True, True, False, True, False],
    )
    if layout == "uniform":
        actual = tuple(read.signals.values.mask[:, ch].tolist() for ch in range(2))
    else:
        actual = tuple(values.mask.tolist() for values in read.signals.values)
    assert actual == expected

    selected = wfdb.read_record(
        tmp_path / "var", channels=[1], kind="digital", layout=layout
    )
    selected_mask = (
        selected.signals.values.mask[:, 0].tolist()
        if layout == "uniform"
        else selected.signals.values[0].mask.tolist()
    )
    assert selected_mask == expected[1]

    destination = tmp_path / f"var_copy_{layout}"
    read.write(destination)
    written = wfdb.read_record(destination, kind="digital", layout=layout)
    source_arrays = (
        [read.signals.values[:, channel] for channel in range(2)]
        if layout == "uniform"
        else read.signals.values
    )
    written_arrays = (
        [written.signals.values[:, channel] for channel in range(2)]
        if layout == "uniform"
        else written.signals.values
    )
    for source_values, written_values in zip(source_arrays, written_arrays):
        source_mask = np.ma.getmaskarray(source_values)
        np.testing.assert_array_equal(source_mask, np.ma.getmaskarray(written_values))
        np.testing.assert_array_equal(
            np.asarray(source_values)[~source_mask],
            np.asarray(written_values)[~source_mask],
        )


@pytest.mark.parametrize(
    ("fmt", "value", "message"),
    [
        ("212", -2048, "collides with format 212"),
        ("212", 2048, "exceed format 212's valid range"),
        ("16", -32768, "collides with format 16"),
        ("16", 32768, "exceed format 16's valid range"),
    ],
)
def test_unmasked_invalid_value_fails_before_files(tmp_path, fmt, value, message):
    """A valid sample cannot become a gap or overflow the target format."""
    read = wfdb.read_record(
        "sample-data/100", stop=10, kind="digital", layout="uniform"
    )
    read.signals.values[0, 0] = value

    with pytest.raises(ValueError, match=message):
        read.write(tmp_path / "copy", formats=fmt)

    assert not list(tmp_path.iterdir())


def test_masked_write_does_not_edit_read_values(tmp_path):
    """Encoding a masked gap leaves the caller's samples and mask intact."""
    source = _write_mixed_segments(tmp_path)
    read = wfdb.read_record(source, kind="digital", layout="uniform")
    original = read.signals.values.copy()

    read.write(tmp_path / "copy", formats="16")

    np.testing.assert_array_equal(read.signals.values.data, original.data)
    np.testing.assert_array_equal(read.signals.values.mask, original.mask)


@pytest.mark.parametrize("layout", ["uniform", "expanded"])
def test_same_kind_conversion_keeps_mask(tmp_path, layout):
    """Copying a digital view retains gaps and independent sample arrays."""
    source = _write_mixed_segments(tmp_path)
    read = wfdb.read_record(source, kind="digital", layout=layout)
    converted = read.to_digital()
    original = (read.signals.values,) if layout == "uniform" else read.signals.values
    copied = (
        (converted.signals.values,) if layout == "uniform" else converted.signals.values
    )
    for first, second in zip(original, copied):
        np.testing.assert_array_equal(np.ma.getmaskarray(first), second.mask)
        assert not np.shares_memory(first, second)


def test_to_physical_keeps_unmasked_format_marker_as_value(tmp_path):
    """An edited unmasked marker is a number until legacy conversion."""
    read = wfdb.read_record("sample-data/100", stop=4, kind="digital", layout="uniform")
    marker = wfdb.io._signal._digi_nan(read._record.fmt[0])
    read.signals.values[0, 0] = marker
    assert not np.ma.getmaskarray(read.signals.values)[0, 0]

    physical = read.to_physical().signals.values
    expected = (marker - read._record.baseline[0]) / read._record.adc_gain[0]
    assert physical[0, 0] == pytest.approx(expected)
    assert not np.isnan(physical[0, 0])

    legacy = read.to_legacy_record()
    assert np.isnan(legacy.dac()[0, 0])
    with pytest.raises(ValueError, match="collides with format 212"):
        read.write(tmp_path / "copy")
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("layout", ["uniform", "expanded"])
def test_to_physical_uses_mask_for_mixed_segment_marker(tmp_path, layout):
    """Flattened segment gaps stay missing, while an edited marker is valid."""
    source = _write_mixed_segments(tmp_path)
    read = wfdb.read_record(source, kind="digital", layout=layout)
    values = read.signals.values if layout == "uniform" else read.signals.values[0]
    if layout == "uniform":
        values[2, 0] = -32768
        assert not values.mask[2, 0]
    else:
        values[2] = -32768
        assert not values.mask[2]

    physical = read.to_physical().signals.values
    column = physical[:, 0] if layout == "uniform" else physical[0]
    assert column[2] == pytest.approx(-32768 / 200)
    assert np.isnan(column[1])
    assert np.isnan(column[4])
