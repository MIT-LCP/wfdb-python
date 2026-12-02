"""Evidence for the private write model and digital mask candidate."""

import copy
import pickle

import numpy as np
import pandas as pd
import pytest
from scipy.signal import filtfilt

import wfdb
from wfdb.io.record import _WriteModel


def test_write_model_captures_current_fields_without_copying_values():
    """A mutable Record is converted at write time, after edits."""
    record = wfdb.read_record(
        "sample-data/100skew", stop=20, kind="digital", layout="uniform"
    )
    record.sig_name[0] = "EDITED"
    record.d_signal[0, 0] = 123
    record.comments = ["before"]
    model = _WriteModel.from_record(record, "d_signal", "uniform", "aligned")

    assert model.channels.channels[0].sig_name == "EDITED"
    assert model.values[0, 0] == 123
    assert np.shares_memory(model.values, record.d_signal)
    assert model.skew is None
    assert record.skew[1] == 3

    record.sig_name[0] = "LATER"
    record.comments[0] = "after"
    assert model.sig_name[0] == "EDITED"
    assert model.comments == ["before"]
    assert not hasattr(model, "_applied_skew")
    assert not hasattr(model, "_read_skew")


@pytest.mark.parametrize("reader", [wfdb.read_record, wfdb.read_signals])
def test_modern_writer_does_not_call_record_constructor(reader, monkeypatch, tmp_path):
    """Both modern writers avoid constructing another Record instance."""
    from wfdb.io.record import Record

    result = reader(
        "sample-data/multi-segment/041s/041s",
        stop=100,
        kind="digital",
        layout="uniform",
    )

    def reject_adapter(*args, **kwargs):
        raise AssertionError("writer constructed a Record adapter")

    monkeypatch.setattr(Record, "__init__", reject_adapter)
    if reader is wfdb.read_record:
        wfdb.write_record(tmp_path / "copy", result)
    else:
        result.write(tmp_path / "copy")
    assert (tmp_path / "copy.hea").is_file()
    assert (tmp_path / "copy.dat").is_file()


def test_model_normalizes_promoted_initial_value(tmp_path):
    """The model can write a NumPy scalar outside legacy header type lists."""
    record = wfdb.Record(
        n_sig=1,
        fs=100,
        sig_len=1,
        fmt=["16"],
        adc_gain=[200.0],
        baseline=[0],
        adc_res=[16],
        adc_zero=[0],
        units=["mV"],
        sig_name=["I"],
        file_name=["source.dat"],
        init_value=[np.uint32(5)],
        checksum=[np.uint32(5)],
        block_size=[0],
        d_signal=np.array([[5]], dtype=np.int16),
    )
    model = _WriteModel.from_record(record, "d_signal", "uniform", None)

    model.write("copy", str(tmp_path), derive_features=False)

    assert model.init_value == [5]
    assert type(model.init_value[0]) is int
    assert model.checksum == [5]
    assert type(model.checksum[0]) is int
    assert (tmp_path / "copy.hea").is_file()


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
    read = wfdb.read_signals(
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

    read = wfdb.read_signals(tmp_path / "source", kind="digital", layout="uniform")
    assert read.signals.values.mask[:, 0].tolist() == [False] * 4
    assert read.signals.values.mask[:, 1].tolist() == [False, True, False, False]
    selected = wfdb.read_signals(
        tmp_path / "source", channels=[1], kind="digital", layout="uniform"
    )
    assert selected.signals.values.mask[:, 0].tolist() == [False, True, False, False]

    (tmp_path / "fixed.hea").write_text("fixed/2 2 100 8\nsource 4\nsource 4\n")
    combined = wfdb.read_signals(tmp_path / "fixed", kind="digital", layout="uniform")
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
    selected_combined = wfdb.read_signals(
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
    reordered = wfdb.read_signals(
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
    written = wfdb.read_signals(tmp_path / "renamed", kind="digital", layout="uniform")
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
    uniform = wfdb.read_signals(
        tmp_path / "multiframe", kind="digital", layout="uniform"
    )
    expanded = wfdb.read_signals(
        tmp_path / "multiframe", kind="digital", layout="expanded"
    )
    assert uniform.signals.values.mask[:, 0].tolist() == [True, False]
    assert expanded.signals.values[0].mask.tolist() == [False, True, False, False]


def test_filling_masked_digital_gap_before_write_keeps_new_value(tmp_path):
    """A filled sample is valid without separately editing a mask."""
    record = wfdb.Record(
        record_name="source",
        n_sig=1,
        fs=100,
        sig_len=3,
        sig_name=["I"],
        units=["mV"],
        fmt=["16"],
        adc_gain=[200.0],
        baseline=[0],
        d_signal=np.ma.array([[1], [-32768], [3]], mask=[[False], [True], [False]]),
    )
    record.d_signal[1, 0] = 7
    wfdb.write_record(tmp_path / "filled", record)
    result = wfdb.read_record(tmp_path / "filled", kind="digital", layout="uniform")
    assert result.d_signal[:, 0].tolist() == [1, 7, 3]


def test_masked_digital_gap_uses_target_format_marker(tmp_path):
    """Changing format retains the missing position, not its old marker."""
    record = wfdb.Record(
        record_name="source",
        n_sig=1,
        fs=100,
        sig_len=3,
        sig_name=["I"],
        units=["mV"],
        fmt=["16"],
        adc_gain=[200.0],
        baseline=[0],
        d_signal=np.ma.array([[1], [-2048], [3]], mask=[[0], [1], [0]]),
    )
    wfdb.write_record(tmp_path / "copy", record)
    result = wfdb.read_record(tmp_path / "copy", kind="digital", layout="uniform")
    assert result.d_signal[:, 0].tolist() == [1, -32768, 3]


def test_no_gap_masked_values_share_storage_with_encoder():
    """A masked-array wrapper with nomask needs no full value copy."""
    record = wfdb.Record(
        n_sig=1,
        fs=100,
        sig_len=3,
        sig_name=["I"],
        units=["mV"],
        fmt=["16"],
        adc_gain=[200.0],
        baseline=[0],
        d_signal=np.ma.array([[1], [2], [3]], mask=np.ma.nomask),
    )
    model = _WriteModel.from_record(record, "d_signal", "uniform", None)
    encoded = model._digital_values_for_encoder()
    assert np.shares_memory(encoded, record.d_signal)


def test_uniform_frame_is_missing_if_any_subsample_is_missing():
    """A masked mean would incorrectly keep a partly missing frame."""
    expanded = np.ma.array([1, -32768, 3, 5], mask=[False, True, False, False]).reshape(
        2, 2
    )
    assert np.ma.mean(expanded, axis=1)[0] == 1
    uniform = np.ma.array(
        np.ma.mean(expanded, axis=1).data,
        mask=np.any(np.ma.getmaskarray(expanded), axis=1),
    )
    assert uniform.mask.tolist() == [True, False]
    assert uniform[1] == 4


def test_unmasked_marker_collision_fails_before_files(tmp_path):
    """An explicit target format cannot turn a valid value into a gap."""
    record = wfdb.Record(
        record_name="source",
        n_sig=1,
        fs=100,
        sig_len=3,
        sig_name=["I"],
        units=["mV"],
        fmt=["16"],
        adc_gain=[200.0],
        baseline=[0],
        d_signal=np.ma.array([[1], [-32768], [3]], mask=np.ma.nomask),
    )
    with pytest.raises(ValueError, match="collides with format 16"):
        wfdb.write_record(tmp_path / "copy", record)
    assert list(tmp_path.iterdir()) == []


def test_masked_array_checks_target_range_before_files(tmp_path):
    """The masked-array path validates every unmasked digital value."""
    record = wfdb.Record(
        record_name="source",
        n_sig=1,
        fs=100,
        sig_len=3,
        sig_name=["I"],
        units=["mV"],
        fmt=["212"],
        adc_gain=[200.0],
        baseline=[0],
        d_signal=np.ma.array([[1], [2048], [3]], mask=np.ma.nomask),
    )
    with pytest.raises(ValueError, match="exceed format 212's valid range"):
        wfdb.write_record(tmp_path / "copy", record)
    assert list(tmp_path.iterdir()) == []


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

    segmented = wfdb.read_record(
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

    flattened = wfdb.read_record(path, kind="digital", layout="uniform")
    assert flattened.d_signal.shape == (6, 1)
    assert flattened.source_segments is not None
    assert flattened.fmt == ["16"]
    assert flattened.d_signal[4, 0] == -2048
    # Looking for the flattened format's marker misses the second gap.
    assert (flattened.d_signal[:, 0] == -32768).tolist() != mask.tolist()
    flattened.d_signal = np.ma.array(flattened.d_signal, mask=mask[:, None])
    wfdb.write_record(tmp_path / "combined", flattened)
    reread = wfdb.read_record(tmp_path / "combined", kind="digital", layout="uniform")
    assert reread.d_signal[:, 0].tolist() == [1, -32768, 3, 4, -32768, 6]


def test_masked_flattened_write_requires_target_fmt(tmp_path):
    """A missing format needs a choice regardless of whether gaps exist."""
    record = wfdb.Record(
        n_sig=1,
        fs=100,
        sig_len=3,
        sig_name=["I"],
        units=["mV"],
        fmt=[None],
        adc_gain=[200.0],
        baseline=[0],
        source_segments=[],
        d_signal=np.ma.array(
            [[1], [-2048], [3]],
            mask=[[False], [True], [False]],
            dtype="int16",
        ),
    )
    for mask in (np.ma.nomask, [[False], [True], [False]]):
        record.d_signal.mask = mask
        with pytest.raises(ValueError, match="target fmt for channel.*0"):
            wfdb.write_record(tmp_path / "copy", record)
        assert not list(tmp_path.iterdir())
    record.fmt = ["32"]
    wfdb.write_record(tmp_path / "copy", record)
    written = wfdb.read_signals(tmp_path / "copy", kind="digital", layout="uniform")
    assert written._record.fmt == ["32"]
    assert written.signals.values.mask[:, 0].tolist() == [False, True, False]
    assert written.signals.values[:, 0].compressed().tolist() == [1, 3]


@pytest.mark.parametrize("layout", ["uniform", "expanded"])
def test_mixed_segment_masked_read_writes_with_same_gaps(tmp_path, layout):
    """A flattened read preserves gaps from both source formats on write."""
    source = _write_mixed_segments(tmp_path)
    read = wfdb.read_signals(source, kind="digital", layout=layout)
    destination = tmp_path / f"copy_{layout}"
    with pytest.raises(ValueError, match="formats for channel.*0"):
        read.write(destination)
    assert not list(tmp_path.glob(f"copy_{layout}*"))
    read.write(destination, formats="16")
    written = wfdb.read_signals(destination, kind="digital", layout=layout)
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
    read = wfdb.read_signals(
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
    written = wfdb.read_signals(destination, kind="digital", layout="uniform")
    np.testing.assert_array_equal(
        np.ma.getmaskarray(read.signals.values),
        np.ma.getmaskarray(written.signals.values),
    )


def test_variable_layout_requires_format_for_absent_channels(tmp_path):
    """A short selection cannot infer formats for never-present channels."""
    source = "sample-data/multi-segment/s00001/s00001-2896-10-10-00-31"
    read = wfdb.read_signals(source, stop=10000, kind="digital", layout="uniform")
    with pytest.raises(ValueError, match=r"formats for channel\(s\) 2, 3"):
        read.write(tmp_path / "copy")
    assert not list(tmp_path.iterdir())
    read.write(tmp_path / "copy", formats="80")
    header = wfdb.read_header(tmp_path / "copy")
    assert [signal.format for signal in header.signals] == ["80"] * 4
    assert (tmp_path / "copy.dat").stat().st_size == 10000 * 4


def test_signal_read_write_groups_explicit_channel_formats(tmp_path):
    """Different requested formats need separate output signal files."""
    source = "sample-data/multi-segment/s00001/s00001-2896-10-10-00-31"
    read = wfdb.read_signals(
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
    read = wfdb.read_signals(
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
    physical = wfdb.read_signals(path, kind="physical", layout="uniform")
    converted = wfdb.read_signals(path, kind="digital", layout="uniform").to_physical()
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


def test_nullable_dataframe_chunks_keep_mixed_format_gaps(tmp_path):
    """A chunk boundary may coincide with a change of source format."""
    path = _write_mixed_segments(tmp_path)
    chunks = []
    for start in (0, 3):
        read = wfdb.read_signals(
            path,
            start=start,
            stop=start + 3,
            kind="digital",
            layout="uniform",
        )
        chunks.append(
            pd.DataFrame({"I": pd.Series(read.signals.values[:, 0], dtype="Int16")})
        )
    values = pd.concat(chunks, ignore_index=True)["I"].tolist()
    assert values == [1, pd.NA, 3, 4, pd.NA, 6]


@pytest.mark.parametrize("layout", ["uniform", "expanded"])
def test_mixed_format_mask_roundtrip_in_both_layouts(tmp_path, layout):
    """Writing a flattened view preserves masks across source formats."""
    path = _write_mixed_segments(tmp_path)
    source = wfdb.read_signals(path, kind="digital", layout=layout)
    source.write(tmp_path / "copy", formats="16")
    written = wfdb.read_signals(tmp_path / "copy", kind="digital", layout=layout)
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
    source = wfdb.read_signals(path, kind="digital", layout="uniform")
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
    written = wfdb.read_signals(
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
    first = wfdb.read_record(tmp_path / "part16", kind="digital", layout="uniform")
    second = wfdb.read_record(tmp_path / "part212", kind="digital", layout="uniform")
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

    read = wfdb.read_signals(tmp_path / "var", kind="digital", layout=layout)
    expected = (
        [False, True, False, True, True, True],
        [True, True, True, False, True, False],
    )
    if layout == "uniform":
        actual = tuple(read.signals.values.mask[:, ch].tolist() for ch in range(2))
    else:
        actual = tuple(values.mask.tolist() for values in read.signals.values)
    assert actual == expected

    selected = wfdb.read_signals(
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
    written = wfdb.read_signals(destination, kind="digital", layout=layout)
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
