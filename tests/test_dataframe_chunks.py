"""Tests for reading WFDB records as bounded DataFrame chunks."""

import datetime
import weakref

import numpy as np
import pandas as pd
import pytest

import wfdb
from tests._legacy_reader import read_mutable_record
from wfdb.io.archive import create_archive


@pytest.mark.parametrize(
    "base_datetime", [None, datetime.datetime(2024, 6, 1, 12, 30, 1, 123000)]
)
def test_chunks_match_full_dataframe(tmp_path, base_datetime):
    signal = np.arange(23, dtype=np.int16)[:, None]
    wfdb.wrsamp(
        "short",
        fs=62.4725,
        units=["mV"],
        sig_name=["ECG"],
        d_signal=signal,
        fmt=["16"],
        adc_gain=[200],
        baseline=[0],
        base_datetime=base_datetime,
        write_dir=str(tmp_path),
    )
    path = str(tmp_path / "short")

    chunks = list(wfdb.iter_dataframes(path, chunk_size=7))
    assert [len(chunk) for chunk in chunks] == [7, 7, 7, 2]
    pd.testing.assert_frame_equal(pd.concat(chunks), wfdb.rdrecord(path).to_dataframe())


def test_range_and_channel_selection():
    path = "sample-data/100"
    chunks = list(
        wfdb.iter_dataframes(
            path,
            chunk_size=6,
            start=3,
            stop=17,
            channel_names=["V5"],
            kind="digital",
        )
    )

    expected = wfdb.rdrecord(path, sampto=17, physical=False).to_dataframe()
    pd.testing.assert_frame_equal(
        pd.concat(chunks), expected.iloc[3:17][["V5"]].astype("Int64")
    )


def test_uniform_table_averages_multi_frequency_channels():
    """The DataFrame contract states the smoothing it performs."""
    path = "sample-data/test01_00s_frame"
    chunks = list(wfdb.iter_dataframes(path, 2, stop=4))
    expected = read_mutable_record(path, layout="uniform", stop=4).to_dataframe()
    pd.testing.assert_frame_equal(pd.concat(chunks), expected)


@pytest.mark.parametrize("alignment", ["aligned", "raw"])
def test_chunked_skew_selection_matches_read_record(alignment):
    path = "sample-data/100skew"
    options = {
        "kind": "digital",
        "signal_alignment": alignment,
        "channels": [1],
    }
    chunks = list(wfdb.iter_dataframes(path, 7, stop=20, **options))
    expected = read_mutable_record(
        path, layout="uniform", stop=20, **options
    ).to_dataframe()
    pd.testing.assert_frame_equal(pd.concat(chunks), expected.astype("Int64"))


def test_header_filename_and_modern_channel_policy():
    chunks = list(
        wfdb.iter_dataframes(
            "sample-data/100.hea",
            3,
            stop=3,
            channel_names=["V5", "absent"],
            missing_channels="ignore",
        )
    )
    assert list(chunks[0].columns) == ["V5"]
    with pytest.raises(ValueError, match="Unknown channel name.*absent"):
        list(wfdb.iter_dataframes("sample-data/100", 3, channel_names=["absent"]))


def test_invalid_modern_options_fail_before_reading():
    with pytest.raises(ValueError, match="kind must be"):
        wfdb.iter_dataframes("missing", 3, kind="analog")
    with pytest.raises(ValueError, match="signal_alignment must be"):
        wfdb.iter_dataframes("missing", 3, signal_alignment="shifted")
    with pytest.raises(TypeError, match="unexpected keyword argument 'pn_dir'"):
        wfdb.iter_dataframes("missing", 3, pn_dir="mitdb")
    with pytest.raises(TypeError, match="unexpected keyword argument 'sampfrom'"):
        wfdb.iter_dataframes("missing", 3, sampfrom=2)


def test_chunks_cross_multi_segment_boundary():
    path = "sample-data/multi-segment/fixed1/v102s"
    chunks = list(wfdb.iter_dataframes(path, chunk_size=7, start=74995, stop=75005))

    assert [len(chunk) for chunk in chunks] == [7, 3]
    expected = wfdb.rdrecord(path, sampto=75005).to_dataframe().iloc[74995:75005]
    pd.testing.assert_frame_equal(pd.concat(chunks), expected)


def test_chunks_cross_variable_layout_boundary():
    path = "sample-data/multi-segment/p000878/p000878-2137-10-26-16-57"
    chunks = list(wfdb.iter_dataframes(path, 7, start=3745, stop=3760))

    expected = wfdb.rdrecord(path, sampto=3760).to_dataframe().iloc[3745:3760]
    pd.testing.assert_frame_equal(pd.concat(chunks), expected)


@pytest.mark.parametrize("return_res", [8, 16, 32, 64])
def test_digital_chunks_with_absent_variable_layout_channels(return_res):
    path = "sample-data/multi-segment/p000878/p000878-2137-10-26-16-57"
    chunks = list(
        wfdb.iter_dataframes(
            path, 1000, stop=7500, kind="digital", resolution=return_res
        )
    )

    assert len(chunks) == 8
    actual = pd.concat(chunks)
    expected = wfdb.read_record(
        path, stop=7500, kind="digital", layout="uniform", resolution=return_res
    ).signals.values
    mask = np.ma.getmaskarray(expected)
    np.testing.assert_array_equal(actual.isna().to_numpy(), mask)
    for channel in range(expected.shape[1]):
        present = ~mask[:, channel]
        np.testing.assert_array_equal(
            actual.iloc[:, channel].to_numpy(na_value=0)[present],
            np.asarray(expected[:, channel])[present],
        )


def test_missing_header_length_is_inferred():
    path = "sample-data/drive02-no-len"
    chunks = list(wfdb.iter_dataframes(path, chunk_size=7, stop=20))

    expected = wfdb.rdrecord(path, sampto=20).to_dataframe()
    pd.testing.assert_frame_equal(pd.concat(chunks), expected)


def test_archive_chunks(tmp_path):
    signal = np.arange(10, dtype=np.int16)[:, None]
    wfdb.wrsamp(
        "archived",
        fs=100,
        units=["mV"],
        sig_name=["ECG"],
        d_signal=signal,
        fmt=["16"],
        adc_gain=[200],
        baseline=[0],
        write_dir=str(tmp_path),
    )
    archive_path = tmp_path / "archived.wfdb"
    create_archive([tmp_path / "archived.hea", tmp_path / "archived.dat"], archive_path)

    chunks = list(wfdb.iter_dataframes(str(archive_path), chunk_size=4))
    expected = wfdb.rdrecord(str(archive_path)).to_dataframe()
    pd.testing.assert_frame_equal(pd.concat(chunks), expected)


@pytest.mark.parametrize("chunk_size", [0, -1, 1.5, True])
def test_invalid_chunk_size(chunk_size):
    error = TypeError if isinstance(chunk_size, (float, bool)) else ValueError
    with pytest.raises(error):
        wfdb.iter_dataframes("sample-data/100", chunk_size)


def test_invalid_range_and_missing_record_raise_at_call():
    with pytest.raises(ValueError, match="stop"):
        wfdb.iter_dataframes("sample-data/100", 10, start=20, stop=10)
    with pytest.raises(FileNotFoundError):
        wfdb.iter_dataframes("sample-data/does-not-exist", 10)


def test_read_is_lazy(monkeypatch):
    from wfdb.io import record

    calls = []
    read_record = record._rdrecord

    def spy(*args, **kwargs):
        calls.append((args, kwargs))
        return read_record(*args, **kwargs)

    monkeypatch.setattr(record, "_rdrecord", spy)
    chunks = wfdb.iter_dataframes("sample-data/100", chunk_size=5, stop=12)
    assert calls == []
    first = next(chunks)
    assert len(first) == 5
    assert len(calls) == 1
    first_ref = weakref.ref(first)
    del first
    assert len(next(chunks)) == 5
    assert len(calls) == 2
    assert first_ref() is None


@pytest.mark.parametrize(
    "path, field",
    [
        ("sample-data/100", "sig_name"),
        (
            "sample-data/multi-segment/p000878/p000878-2137-10-26-16-57",
            "seg_name",
        ),
    ],
)
def test_cached_header_lists_are_independent(path, field):
    """Window edits do not change header metadata saved for later windows."""
    from wfdb.io import record

    cache = {}
    first = record._cached_record_header(path, None, None, cache)
    original = getattr(first, field).copy()
    getattr(first, field).append("changed")

    second = record._cached_record_header(path, None, None, cache)
    assert getattr(second, field) == original
    getattr(second, field).append("changed again")
    cached = cache[(path, None)].source
    if field == "sig_name":
        assert [signal.sig_name for signal in cached.signals] == original
    else:
        assert [getattr(segment, field) for segment in cached.segments] == original
