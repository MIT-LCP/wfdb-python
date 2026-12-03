"""Missing digital samples in whole-record and chunked DataFrames."""

import numpy as np
import pandas as pd

import wfdb


def _assert_nullable_values(series, values):
    """Check integer values and missing positions across pandas versions."""
    expected = pd.Series(values, dtype=series.dtype)
    pd.testing.assert_series_equal(
        series.reset_index(drop=True), expected, check_names=False
    )


def _write_mixed_segments(
    tmp_path,
    cases=(("part16", "16", [-2048, -32768, 3]), ("part212", "212", [4, -2048, 6])),
):
    """Write two fixed-layout segments with distinct missing markers."""
    segments = []
    for name, fmt, samples in cases:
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
    wfdb.MultiRecord(
        record_name="mixed",
        n_sig=1,
        fs=100,
        sig_len=6,
        seg_name=[segment.record_name for segment in segments],
        seg_len=[3, 3],
        segments=segments,
        layout="fixed",
    ).wrsamp(write_dir=str(tmp_path))
    return tmp_path / "mixed"


def test_digital_chunks_preserve_mixed_format_gaps(tmp_path):
    """A chunk spanning segment formats retains both missing positions."""
    path = _write_mixed_segments(tmp_path)
    chunks = list(wfdb.iter_dataframes(path, chunk_size=4, kind="digital"))

    assert [len(chunk) for chunk in chunks] == [4, 2]
    frame = pd.concat(chunks)
    assert str(frame["I"].dtype) == "Int64"
    _assert_nullable_values(frame["I"], [-2048, pd.NA, 3, 4, pd.NA, 6])
    read = wfdb.read_signals(path, kind="digital", layout="uniform")
    np.testing.assert_array_equal(frame["I"].isna(), read.signals.values.mask[:, 0])


def test_digital_chunks_keep_valid_value_equal_to_another_formats_marker(tmp_path):
    """A no-gap mask remains authoritative after mixed-format flattening."""
    path = _write_mixed_segments(
        tmp_path,
        cases=(("part212", "212", [1, 2, 3]), ("part16", "16", [-2048, 4, 5])),
    )

    frame = pd.concat(wfdb.iter_dataframes(path, chunk_size=4, kind="digital"))

    assert frame["I"].tolist() == [1, 2, 3, -2048, 4, 5]
    assert not frame["I"].isna().any()


def test_variable_layout_chunks_match_masked_signal_read():
    """Absent channels and segment gaps agree across modern digital readers."""
    path = "sample-data/multi-segment/p000878/p000878-2137-10-26-16-57"
    options = {"kind": "digital", "channels": [1, 0], "stop": 7500}
    chunks = list(wfdb.iter_dataframes(path, chunk_size=700, **options))
    frame = pd.concat(chunks)
    read = wfdb.read_signals(path, layout="uniform", **options)
    values = read.signals.values

    assert list(frame.columns) == read._record.sig_name
    np.testing.assert_array_equal(frame.isna().to_numpy(), np.ma.getmaskarray(values))
    for channel in range(values.shape[1]):
        present = ~np.ma.getmaskarray(values)[:, channel]
        np.testing.assert_array_equal(
            frame.iloc[:, channel].to_numpy(na_value=0)[present],
            np.asarray(values[:, channel])[present],
        )


def test_record_to_dataframe_uses_declared_marker():
    """A plain digital Record maps its format's marker to pd.NA."""
    record = wfdb.Record(
        n_sig=1,
        fs=100,
        sig_len=3,
        sig_name=["I"],
        fmt=["16"],
        d_signal=np.array([[1], [-32768], [3]], dtype="int16"),
    )

    frame = record.to_dataframe()

    assert str(frame["I"].dtype) == "Int16"
    _assert_nullable_values(frame["I"], [1, pd.NA, 3])


def test_record_to_dataframe_does_not_guess_marker_without_format():
    """A manually constructed Record with no format keeps valid integers."""
    record = wfdb.Record(
        n_sig=1,
        fs=100,
        sig_len=2,
        sig_name=["I"],
        d_signal=np.array([[0], [1]], dtype="uint8"),
    )

    frame = record.to_dataframe()

    assert str(frame["I"].dtype) == "UInt8"
    assert frame["I"].tolist() == [0, 1]


def test_record_to_dataframe_respects_attached_mask():
    """An attached mask overrides the header marker when values were edited."""
    record = wfdb.Record(
        n_sig=1,
        fs=100,
        sig_len=3,
        sig_name=["I"],
        fmt=["16"],
        d_signal=np.ma.array(
            [[-32768], [-2048], [3]],
            mask=[[False], [True], [False]],
            dtype="int16",
        ),
    )

    frame = record.to_dataframe()

    _assert_nullable_values(frame["I"], [-32768, pd.NA, 3])
    record.d_signal[1, 0] = 7
    _assert_nullable_values(record.to_dataframe()["I"], [-32768, 7, 3])


def test_expanded_digital_dataframe_keeps_channel_masks_and_names():
    """Expanded equal-length channels keep masks and duplicate names."""
    record = wfdb.Record(
        n_sig=2,
        fs=100,
        sig_len=3,
        sig_name=["ECG", "ECG"],
        fmt=["16", "212"],
        samps_per_frame=[1, 1],
        e_d_signal=[
            np.ma.array([1, -32768, 3], mask=[False, True, False]),
            np.ma.array([4, -2048, 6], mask=[False, True, False]),
        ],
    )

    frame = record.to_dataframe()

    assert list(frame.columns) == ["ECG", "ECG"]
    _assert_nullable_values(frame.iloc[:, 0], [1, pd.NA, 3])
    _assert_nullable_values(frame.iloc[:, 1], [4, pd.NA, 6])
