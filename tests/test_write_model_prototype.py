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
    writable = model.to_encoder_record("copy")
    assert writable.sig_name[0] == "EDITED"
    assert writable.comments == ["before"]
    assert writable._applied_skew is None
    assert writable._read_skew is None
    assert writable.skew is None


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


@pytest.mark.xfail(strict=True, reason="segment marker lost during flattening")
def test_digital_conversion_keeps_mixed_segment_missing(tmp_path):
    """Digital-to-physical conversion should retain every segment's gaps."""
    path = _write_mixed_segments(tmp_path)
    physical = wfdb.read_signals(path, kind="physical", layout="uniform")
    converted = wfdb.read_signals(path, kind="digital", layout="uniform").to_physical()
    assert np.isnan(physical.signals.values[4, 0])
    assert np.isnan(converted.signals.values[4, 0])
