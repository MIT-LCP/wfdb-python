"""Tests for wfdb.processing.signal_quality."""

from __future__ import annotations

import dataclasses
import datetime
import math
import warnings
from dataclasses import replace

import numpy as np
import pytest

import wfdb
from wfdb.io.record import MultiRecord, Record, SourceSelection
from wfdb.io.segment_values import SegmentData
from wfdb.io.signal_values import RecordData


def _make_record(
    *,
    p_signal=None,
    d_signal=None,
    e_p_signal=None,
    e_d_signal=None,
    fs=100.0,
    sig_name=None,
    units=None,
    fmt=None,
    adc_res=None,
    adc_zero=None,
    adc_gain=None,
    baseline=None,
    samps_per_frame=None,
    n_sig=None,
    sig_len=None,
):
    """Build a legacy Record for unit tests without touching disk."""
    return Record(
        record_name="test",
        p_signal=p_signal,
        d_signal=d_signal,
        e_p_signal=e_p_signal,
        e_d_signal=e_d_signal,
        fs=fs,
        sig_name=sig_name,
        units=units,
        fmt=fmt,
        adc_res=adc_res,
        adc_zero=adc_zero,
        adc_gain=adc_gain,
        baseline=baseline,
        samps_per_frame=samps_per_frame,
        n_sig=n_sig,
        sig_len=sig_len,
    )


def _write_single_segment_record(
    tmp_path,
    name,
    header_lines,
    raw_bytes,
    dat_name=None,
):
    """Write a minimal single-segment WFDB record to tmp_path."""
    dat_file = tmp_path / (dat_name or f"{name}.dat")
    dat_file.write_bytes(raw_bytes)
    hea_file = tmp_path / f"{name}.hea"
    hea_file.write_text("\n".join(header_lines) + "\n", encoding="ascii")
    return tmp_path / name


def test_public_exports_and_dataclass_contracts():
    """Exports live in wfdb.processing without exposing the private module."""
    from wfdb.processing import QualityInterval, SignalQuality, signal_quality

    assert "signal_quality" in wfdb.processing.__all__
    assert "SignalQuality" in wfdb.processing.__all__
    assert "QualityInterval" in wfdb.processing.__all__
    assert "_signal_quality" not in wfdb.processing.__all__

    interval = QualityInterval(start=0, stop=10, start_time=0.0, stop_time=0.1)
    assert hasattr(QualityInterval, "__slots__")
    with pytest.raises(dataclasses.FrozenInstanceError):
        interval.start = 1

    quality = SignalQuality(
        missing=0.0,
        flat=0.0,
        clipped=0.0,
        out_of_range=None,
        min=-1.0,
        max=1.0,
        mean=0.0,
        std=0.5,
        n_samples=10,
        n_valid=10,
        fs=100.0,
        units="mV",
    )
    assert quality.intervals is None
    with pytest.raises(dataclasses.FrozenInstanceError):
        quality.missing = 1.0

    # No matplotlib dependency imported by the module.
    import wfdb.processing._signal_quality as mod

    assert "matplotlib" not in vars(mod)
    assert callable(signal_quality)


@pytest.mark.parametrize(
    "bad_record",
    [None, 123, "sample-data/100", np.zeros((10, 1)), {"ECG": [1, 2, 3]}],
)
def test_invalid_record_type_raises_type_error(bad_record):
    from wfdb.processing import signal_quality

    with pytest.raises(TypeError):
        signal_quality(bad_record)


@pytest.mark.parametrize(
    "bad_fs",
    [None, 0, -100.0, float("nan"), float("inf"), float("-inf"), True, False, "100"],
)
def test_invalid_fs_raises_value_error(bad_fs):
    from wfdb.processing import signal_quality

    rec = _make_record(p_signal=np.zeros((4, 1)), fs=bad_fs, sig_name=["ECG"])
    with pytest.raises(ValueError):
        signal_quality(rec)


@pytest.mark.parametrize(
    "bad_flat",
    [
        0,
        -2.0,
        float("nan"),
        float("inf"),
        float("-inf"),
        True,
        False,
        "2.0",
        datetime.timedelta(0),
        datetime.timedelta(seconds=-1),
    ],
)
def test_invalid_flat_duration_raises_value_error(bad_flat):
    from wfdb.processing import signal_quality

    rec = _make_record(p_signal=np.zeros((4, 1)), fs=100.0, sig_name=["ECG"])
    with pytest.raises(ValueError):
        signal_quality(rec, flat_duration=bad_flat)


@pytest.mark.parametrize("param", ["limits", "unit_limits"])
@pytest.mark.parametrize(
    "bad_mapping",
    [[("ECG", (0, 1))], "ECG", 42, {("ECG",): (0, 1)}],
)
def test_invalid_limits_container_or_key_type_raises_type_error(param, bad_mapping):
    from wfdb.processing import signal_quality

    rec = _make_record(p_signal=np.zeros((4, 1)), fs=100.0, sig_name=["ECG"])
    with pytest.raises(TypeError):
        signal_quality(rec, **{param: bad_mapping})


@pytest.mark.parametrize("param", ["limits", "unit_limits"])
@pytest.mark.parametrize(
    "bad_mapping",
    [
        {"": (0.0, 1.0)},
        {"ECG": (None, None)},
        {"ECG": (5.0, 1.0)},
        {"ECG": (float("nan"), 1.0)},
        {"ECG": (0.0, float("inf"))},
        {"ECG": (float("-inf"), 1.0)},
        {"ECG": (True, 1.0)},
        {"ECG": (0.0, False)},
        {"ECG": ("0", 1.0)},
        {"ECG": "ab"},
        {"ECG": b"ab"},
        {"ECG": (1.0,)},
        {"ECG": (1.0, 2.0, 3.0)},
        {"ECG": 5.0},
        {"ECG": {1.0, 2.0}},
    ],
)
def test_invalid_limits_values_raise_value_error(param, bad_mapping):
    from wfdb.processing import signal_quality

    rec = _make_record(p_signal=np.zeros((4, 1)), fs=100.0, sig_name=["ECG"])
    with pytest.raises(ValueError):
        signal_quality(rec, **{param: bad_mapping})


def test_parameter_validation_runs_even_on_zero_channel_record():
    from wfdb.processing import signal_quality

    rec = _make_record(p_signal=np.empty((4, 0)), fs=100.0, sig_name=[])
    assert signal_quality(rec) == {}
    with pytest.raises(ValueError):
        signal_quality(rec, flat_duration=-1.0)
    with pytest.raises(TypeError):
        signal_quality(rec, limits=[("ECG", (0, 1))])


def test_legacy_record_validation_errors():
    from wfdb.processing import signal_quality

    # Header-only record with no signal arrays.
    header_only = wfdb.rdheader("sample-data/100")
    with pytest.raises(ValueError):
        signal_quality(header_only)

    # Bad array dimensions and dtypes.
    with pytest.raises(ValueError):
        signal_quality(_make_record(p_signal=np.zeros(10), fs=100.0))
    with pytest.raises(ValueError):
        signal_quality(_make_record(d_signal=np.zeros((10, 1), dtype=float), fs=100.0))
    with pytest.raises(ValueError):
        signal_quality(
            _make_record(e_p_signal=[np.zeros((4, 1))], fs=100.0, sig_name=["A"])
        )
    with pytest.raises(ValueError):
        signal_quality(
            _make_record(
                e_p_signal=[np.zeros(4), np.zeros(5)],
                fs=100.0,
                sig_name=["A", "B"],
                samps_per_frame=[1, 1],
            )
        )
    with pytest.raises(ValueError):
        signal_quality(
            _make_record(p_signal=np.zeros((4, 2)), fs=100.0, sig_name=["A"])
        )
    with pytest.raises(ValueError):
        signal_quality(_make_record(p_signal=np.zeros((4, 2)), fs=100.0, units=["mV"]))
    with pytest.raises(ValueError):
        signal_quality(_make_record(p_signal=np.zeros((4, 2)), fs=100.0, fmt="16"))
    with pytest.raises(ValueError):
        signal_quality(
            _make_record(p_signal=np.zeros((4, 2)), fs=100.0, adc_gain=[200.0])
        )
    with pytest.raises(ValueError):
        signal_quality(_make_record(p_signal=np.zeros((4, 2)), fs=100.0, baseline=[0]))
    with pytest.raises(ValueError):
        signal_quality(_make_record(p_signal=np.zeros((4, 2)), fs=100.0, adc_res=[12]))
    with pytest.raises(ValueError):
        signal_quality(_make_record(p_signal=np.zeros((4, 2)), fs=100.0, adc_zero=[0]))
    with pytest.raises(ValueError):
        signal_quality(
            _make_record(p_signal=np.zeros((4, 2)), fs=100.0, samps_per_frame=[1])
        )
    with pytest.raises(ValueError):
        signal_quality(_make_record(p_signal=np.zeros((4, 2)), fs=100.0, n_sig=3))
    with pytest.raises(ValueError):
        signal_quality(_make_record(p_signal=np.zeros((4, 2)), fs=100.0, sig_len=5))


def test_multirecord_header_only_raises_value_error():
    from wfdb.processing import signal_quality

    multi_header = wfdb.rdheader(
        "sample-data/multi-segment/p000878/p000878-2137-10-26-16-57"
    )
    assert isinstance(multi_header, MultiRecord)
    assert multi_header.segments is None
    with pytest.raises(ValueError):
        signal_quality(multi_header)


def test_channel_key_disambiguation_and_order():
    from wfdb.processing import signal_quality

    sig = np.column_stack([np.arange(4.0), np.arange(4.0) + 10, np.arange(4.0) + 20])
    rec = _make_record(p_signal=sig, fs=10.0, sig_name=["ECG", "ECG", "ECG_2"])
    result = signal_quality(rec, flat_duration=None)
    assert list(result.keys()) == ["ECG", "ECG_3", "ECG_2"]
    assert result["ECG"].min == 0.0
    assert result["ECG_3"].min == 10.0
    assert result["ECG_2"].min == 20.0

    rec2 = _make_record(p_signal=sig, fs=10.0, sig_name=[None, "", "ch_0"])
    result2 = signal_quality(rec2, flat_duration=None)
    assert list(result2.keys()) == ["ch_0", "ch_1", "ch_0_2"]

    rec3 = _make_record(p_signal=sig, fs=10.0, sig_name=["A_2", "A", "A"])
    result3 = signal_quality(rec3, flat_duration=None)
    assert list(result3.keys()) == ["A_2", "A", "A_3"]


def test_zero_samples_and_all_missing_semantics():
    from wfdb.processing import QualityInterval, signal_quality

    # Zero samples: all fractions and stats are None.
    empty = _make_record(
        p_signal=np.empty((0, 1), dtype=np.float64),
        fs=100.0,
        sig_name=["ECG"],
        units=["mV"],
        fmt=["16"],
        adc_gain=[200.0],
        baseline=[0],
    )
    q_empty = signal_quality(
        empty, limits={"ECG": (-5.0, 5.0)}, include_intervals=True
    )["ECG"]
    assert q_empty.missing is None
    assert q_empty.flat is None
    assert q_empty.clipped is None
    assert q_empty.out_of_range is None
    assert q_empty.min is None
    assert q_empty.max is None
    assert q_empty.mean is None
    assert q_empty.std is None
    assert q_empty.n_samples == 0
    assert q_empty.n_valid == 0
    assert q_empty.fs == 100.0
    assert q_empty.units == "mV"
    assert q_empty.intervals == {
        "missing": (),
        "flat": (),
        "clipped": (),
        "out_of_range": (),
    }

    # All-missing with determinable clipping & limits: 0.0 (not None), no warnings.
    all_nan = _make_record(
        p_signal=np.array([[np.nan], [np.inf], [-np.inf]], dtype=np.float64),
        fs=10.0,
        sig_name=["ECG"],
        units=["mV"],
        fmt=["16"],
        adc_gain=[200.0],
        baseline=[0],
    )
    q_nan = signal_quality(
        all_nan, flat_duration=0.2, limits={"ECG": (-5.0, 5.0)}, include_intervals=True
    )["ECG"]
    assert q_nan.missing == 1.0
    assert q_nan.flat == 0.0
    assert q_nan.clipped == 0.0
    assert q_nan.out_of_range == 0.0
    assert q_nan.min is None
    assert q_nan.max is None
    assert q_nan.mean is None
    assert q_nan.std is None
    assert q_nan.n_samples == 3
    assert q_nan.n_valid == 0
    assert q_nan.intervals == {
        "missing": (QualityInterval(0, 3, 0.0, 0.3),),
        "flat": (),
        "clipped": (),
        "out_of_range": (),
    }

    # All-missing without bounds or limits -> clipped=None, out_of_range=None.
    all_nan_nobounds = _make_record(
        p_signal=np.full((3, 1), np.nan), fs=10.0, sig_name=["ECG"]
    )
    q_nb = signal_quality(all_nan_nobounds, flat_duration=None)["ECG"]
    assert q_nb.missing == 1.0
    assert q_nb.flat is None
    assert q_nb.clipped is None
    assert q_nb.out_of_range is None


def test_flat_detection_rounding_timedelta_and_separate_adjacent_runs():
    from wfdb.processing import QualityInterval, signal_quality

    # 0.14 * 100.0 == 14.000000000000002 -> must require 14 samples, not 15.
    vals = np.concatenate([np.full(14, 1.5), np.arange(6, dtype=np.float64)])
    rec = _make_record(p_signal=vals[:, None], fs=100.0, sig_name=["S"])
    q = signal_quality(rec, flat_duration=0.14, include_intervals=True)["S"]
    assert q.flat == pytest.approx(14 / 20)
    assert q.intervals["flat"] == (QualityInterval(0, 14, 0.0, 0.14),)

    # Non-integer exact product -> ceil (0.01 * 250 = 2.5 -> 3).
    vals2 = np.array([1.0, 1.0, 2.0, 2.0, 2.0, 3.0])
    rec2 = _make_record(p_signal=vals2[:, None], fs=250.0, sig_name=["S"])
    q2 = signal_quality(rec2, flat_duration=0.01, include_intervals=True)["S"]
    assert q2.flat == pytest.approx(3 / 6)
    assert q2.intervals["flat"] == (QualityInterval(2, 5, 2 / 250.0, 5 / 250.0),)

    # Clamped to min_run >= 2 even for tiny flat_duration; timedelta matches float.
    vals3 = np.array([1.0, 2.0, 2.0, 3.0])
    rec3 = _make_record(p_signal=vals3[:, None], fs=100.0, sig_name=["S"])
    q_float = signal_quality(rec3, flat_duration=0.001, include_intervals=True)["S"]
    q_td = signal_quality(
        rec3, flat_duration=datetime.timedelta(milliseconds=1), include_intervals=True
    )["S"]
    assert q_float == q_td
    assert q_float.flat == pytest.approx(2 / 4)
    assert q_float.intervals["flat"] == (QualityInterval(1, 3, 0.01, 0.03),)

    # Adjacent runs of distinct values stay separate; NaN breaks runs; -0.0 == 0.0.
    vals4 = np.array([0.0, -0.0, 0.0, 2.0, 2.0, np.nan, 2.0, 2.0])
    rec4 = _make_record(p_signal=vals4[:, None], fs=10.0, sig_name=["S"])
    q4 = signal_quality(rec4, flat_duration=0.2, include_intervals=True)["S"]
    assert q4.missing == pytest.approx(1 / 8)
    assert q4.flat == pytest.approx(7 / 8)
    assert q4.intervals["flat"] == (
        QualityInterval(0, 3, 0.0, 0.3),
        QualityInterval(3, 5, 0.3, 0.5),
        QualityInterval(6, 8, 0.6, 0.8),
    )

    # flat_duration=None disables flat metric.
    q_none = signal_quality(rec4, flat_duration=None, include_intervals=True)["S"]
    assert q_none.flat is None
    assert q_none.intervals["flat"] == ()

    # Huge flat_duration overflowing flat_duration * sig_fs does not raise.
    q_huge_dur = signal_quality(rec4, flat_duration=1e308, include_intervals=True)["S"]
    assert q_huge_dur.flat == 0.0
    assert q_huge_dur.intervals["flat"] == ()


def test_clipped_bounds_intersection_int64_precision_and_overlap():
    from wfdb.processing import QualityInterval, signal_quality

    # Format 212 [-2047, 2047] intersected with adc_res=11, adc_zero=1024 [0, 2047]
    # gives [0, 2047]. Sample -2048 is the missing marker.
    d = np.array([-2048, 0, 1, 1024, 2046, 2047, 2047, 2047], dtype=np.int16)
    rec = _make_record(
        d_signal=d[:, None],
        fs=10.0,
        sig_name=["MLII"],
        units=["mV"],
        fmt=["212"],
        adc_res=[11],
        adc_zero=[1024],
        adc_gain=[200.0],
        baseline=[1024],
    )
    q = signal_quality(
        rec, flat_duration=0.3, limits={"MLII": (-5.0, 5.0)}, include_intervals=True
    )["MLII"]
    assert q.missing == pytest.approx(1 / 8)
    # 0 -> -5.12 mV (clipped & OOR), 1 -> -5.115 mV (OOR), 2046 -> +5.11 mV (OOR),
    # 2047 -> +5.115 mV (clipped & OOR & flat x3).
    assert q.clipped == pytest.approx(4 / 8)
    assert q.flat == pytest.approx(3 / 8)
    assert q.out_of_range == pytest.approx(6 / 8)
    assert q.intervals["clipped"] == (
        QualityInterval(1, 2, 0.1, 0.2),
        QualityInterval(5, 8, 0.5, 0.8),
    )
    assert q.intervals["flat"] == (QualityInterval(5, 8, 0.5, 0.8),)

    # Format 8 has no missing marker, full 32-bit range [-2^31, 2^31 - 1].
    d8 = np.array([-(2**31), 0, 2**31 - 1], dtype=np.int32)
    rec8 = _make_record(d_signal=d8[:, None], fs=10.0, sig_name=["S"], fmt=["8"])
    q8 = signal_quality(rec8, flat_duration=None)["S"]
    assert q8.missing == 0.0
    assert q8.clipped == pytest.approx(2 / 3)
    assert q8.units is None  # digital uncalibrated

    # Exact int64 precision with adc_res=64 (float64 loses precision at 2^63).
    d64 = np.array([-(2**63), -(2**63) + 1, 2**63 - 2, 2**63 - 1], dtype=np.int64)
    rec64 = _make_record(
        d_signal=d64[:, None], fs=10.0, sig_name=["S"], adc_res=[64], adc_zero=[0]
    )
    q64 = signal_quality(rec64, flat_duration=None)["S"]
    assert q64.clipped == pytest.approx(2 / 4)

    # Disjoint format + ADC bounds -> clipped=None.
    rec_disjoint = _make_record(
        d_signal=np.array([[0], [1]], dtype=np.int16),
        fs=10.0,
        sig_name=["S"],
        fmt=["80"],
        adc_res=[8],
        adc_zero=[5000],
    )
    assert signal_quality(rec_disjoint, flat_duration=None)["S"].clipped is None

    # Physical extreme finite values overflow float64*gain without RuntimeWarning.
    rec_huge = _make_record(
        p_signal=np.array([[1e308], [-1e308], [0.0]], dtype=np.float64),
        fs=10.0,
        sig_name=["S"],
        fmt=["16"],
        adc_gain=[200.0],
        baseline=[0],
    )
    q_huge = signal_quality(rec_huge, flat_duration=None)["S"]
    assert q_huge.clipped == pytest.approx(2 / 3)


def test_out_of_range_precedence_case_sensitivity_and_inclusive_edges():
    from wfdb.processing import QualityInterval, signal_quality

    # Duplicate raw name "ECG" -> keys "ECG" and "ECG_2".
    # Inclusive boundaries: -1.0 and 1.0 are in range.
    sig = np.column_stack(
        [
            np.array([-1.5, -1.0, 0.0, 1.0, 1.5]),
            np.array([-1.5, -1.0, 0.0, 1.0, 1.5]),
            np.array([0.0, 50.0, 100.0, 200.0, 250.0]),
        ]
    )
    rec = _make_record(
        p_signal=sig,
        fs=10.0,
        sig_name=["ECG", "ECG", "ABP"],
        units=["mV", "mV", "mmHg"],
    )
    res = signal_quality(
        rec,
        flat_duration=None,
        limits={"ECG": (-1.0, 1.0), "ECG_2": (-2.0, 1.0), "abp": (0.0, 100.0)},
        unit_limits={"mV": (-0.5, 0.5), "mmHg": (None, 200.0), "MMHG": (0.0, 10.0)},
        include_intervals=True,
    )
    # Channel 0 ("ECG"): limits["ECG"] overrides unit_limits["mV"] -> -1.5, 1.5 OOR.
    assert res["ECG"].out_of_range == pytest.approx(2 / 5)
    assert res["ECG"].intervals["out_of_range"] == (
        QualityInterval(0, 1, 0.0, 0.1),
        QualityInterval(4, 5, 0.4, 0.5),
    )
    # Channel 1 ("ECG_2"): limits["ECG_2"] overrides limits["ECG"] -> only 1.5 OOR.
    assert res["ECG_2"].out_of_range == pytest.approx(1 / 5)
    # Channel 2 ("ABP"): lowercase "abp" does not match; "mmHg" matches (<=200).
    assert res["ABP"].out_of_range == pytest.approx(1 / 5)

    # Without limits["ECG_2"], raw name limits["ECG"] applies to both ECG channels.
    res_raw = signal_quality(rec, flat_duration=None, limits={"ECG": (-1.0, 1.0)})
    assert res_raw["ECG"].out_of_range == pytest.approx(2 / 5)
    assert res_raw["ECG_2"].out_of_range == pytest.approx(2 / 5)
    assert res_raw["ABP"].out_of_range is None


def test_legacy_record_precedence_and_immutability():
    from wfdb.processing import signal_quality

    # Strict precedence: e_p_signal > e_d_signal > p_signal > d_signal.
    rec = _make_record(
        e_p_signal=[np.array([10.0, 20.0, 30.0, 40.0])],
        e_d_signal=[np.array([1, 2, 3, 4], dtype=np.int16)],
        p_signal=np.array([[100.0], [200.0]]),
        d_signal=np.array([[1000], [2000]], dtype=np.int16),
        fs=50.0,
        sig_name=["S"],
        units=["mV"],
        fmt=["16"],
        adc_gain=[1.0],
        baseline=[0],
        samps_per_frame=[2],
    )
    before_sig_name = list(rec.sig_name)
    before_e_p = rec.e_p_signal[0].copy()

    q = signal_quality(rec, flat_duration=None)["S"]
    assert q.n_samples == 4
    assert q.fs == 100.0
    assert q.min == 10.0
    assert q.max == 40.0
    assert rec.sig_name == before_sig_name
    assert np.array_equal(rec.e_p_signal[0], before_e_p)

    # Without e_p_signal, e_d_signal wins over p_signal and d_signal.
    rec2 = _make_record(
        e_d_signal=[np.array([1, 2, 3, 4], dtype=np.int16)],
        p_signal=np.array([[100.0], [200.0]]),
        d_signal=np.array([[1000], [2000]], dtype=np.int16),
        fs=50.0,
        sig_name=["S"],
        units=["mV"],
        fmt=["16"],
        adc_gain=[1.0],
        baseline=[0],
        samps_per_frame=[2],
    )
    q2 = signal_quality(rec2, flat_duration=None)["S"]
    assert q2.n_samples == 4
    assert q2.min == 1.0
    assert q2.max == 4.0

    # Legacy digital format "0" -> 100% missing.
    rec_fmt0 = _make_record(
        d_signal=np.array([[1], [2], [3]], dtype=np.int16),
        fs=10.0,
        sig_name=["NULL"],
        fmt=["0"],
    )
    q0 = signal_quality(rec_fmt0, flat_duration=None)["NULL"]
    assert q0.missing == 1.0
    assert q0.n_valid == 0

    # Legacy MaskedArray in d_signal respects mask directly.
    masked = np.ma.array(
        np.array([[10], [20], [-32768]], dtype=np.int16),
        mask=np.array([[False], [True], [False]]),
    )
    rec_ma = _make_record(
        d_signal=masked,
        fs=10.0,
        sig_name=["S"],
        fmt=["16"],
        adc_gain=[1.0],
        baseline=[0],
    )
    q_ma = signal_quality(rec_ma, flat_duration=None)["S"]
    assert q_ma.missing == pytest.approx(1 / 3)
    assert q_ma.n_valid == 2


def test_uncalibrated_record_data_physical_digital_parity(tmp_path):
    """Uncalibrated channels match on clipped in physical and digital reads."""
    from wfdb.processing import signal_quality

    # Format 16, gain=0 (uncalibrated -> WFDB decodes with default gain 200),
    # adc_res=12, adc_zero=0 => clipped bounds [-2048, 2047].
    samples = np.array([-32768, -2048, -100, 0, 100, 2047], dtype="<i2")
    path = _write_single_segment_record(
        tmp_path,
        "uncal",
        [
            "uncal 1 100 6",
            "uncal.dat 16 0/mV 12 0 0 0 0 ECG",
        ],
        samples.tobytes(),
    )
    rec_phys = wfdb.read_record(path, kind="physical", layout="uniform")
    rec_digi = wfdb.read_record(path, kind="digital", layout="uniform")

    assert rec_phys.metadata.signals[0].adc_gain is None
    assert rec_digi.metadata.signals[0].adc_gain is None

    qp = signal_quality(rec_phys, flat_duration=None, limits={"ECG": (-5.0, 5.0)})[
        "ECG"
    ]
    qd = signal_quality(rec_digi, flat_duration=None, limits={"ECG": (-5.0, 5.0)})[
        "ECG"
    ]

    assert qp.missing == pytest.approx(1 / 6)
    assert qd.missing == pytest.approx(1 / 6)
    assert qp.clipped == pytest.approx(2 / 6)
    assert qd.clipped == pytest.approx(2 / 6)
    # Digital uncalibrated: ADU stats, units=None, out_of_range=None.
    assert qd.units is None
    assert qd.out_of_range is None
    assert qd.min == -2048.0
    assert qd.max == 2047.0
    # Physical uncalibrated: physical values decoded with gain 200, units="mV".
    assert qp.units == "mV"
    assert qp.min == pytest.approx(-2048 / 200.0)
    assert qp.max == pytest.approx(2047 / 200.0)


def test_sample_data_100_and_mixedsignals_uniform_vs_expanded():
    from wfdb.processing import signal_quality

    # Record 100: physical vs digital RecordData and legacy Record parity.
    r_phys = wfdb.read_record(
        "sample-data/100", stop=2000, kind="physical", layout="uniform"
    )
    r_digi = wfdb.read_record(
        "sample-data/100", stop=2000, kind="digital", layout="uniform"
    )
    r_leg = wfdb.rdrecord("sample-data/100", sampto=2000)

    qp = signal_quality(r_phys, unit_limits={"mV": (-2.0, 2.0)}, include_intervals=True)
    qd = signal_quality(r_digi, unit_limits={"mV": (-2.0, 2.0)}, include_intervals=True)
    ql = signal_quality(r_leg, unit_limits={"mV": (-2.0, 2.0)}, include_intervals=True)

    assert list(qp.keys()) == ["MLII", "V5"]
    for ch in ("MLII", "V5"):
        assert qp[ch].n_samples == 2000
        assert qp[ch].n_valid == 2000
        assert qp[ch].fs == 360.0
        assert qp[ch].units == "mV"
        assert qp[ch].missing == 0.0
        assert type(qp[ch].min) is float
        assert type(qp[ch].std) is float
        assert qp[ch].min == pytest.approx(qd[ch].min)
        assert qp[ch].max == pytest.approx(qd[ch].max)
        assert qp[ch].mean == pytest.approx(qd[ch].mean)
        assert qp[ch].std == pytest.approx(qd[ch].std)
        assert qp[ch].clipped == qd[ch].clipped == ql[ch].clipped
        assert qp[ch].out_of_range == qd[ch].out_of_range == ql[ch].out_of_range
        assert qp[ch].flat == qd[ch].flat == ql[ch].flat
        assert qp[ch].intervals == qd[ch].intervals

    # Direct verification against numpy on MLII.
    mlii = r_phys.signals.values[:, 0]
    assert qp["MLII"].min == pytest.approx(float(np.min(mlii)))
    assert qp["MLII"].max == pytest.approx(float(np.max(mlii)))
    assert qp["MLII"].mean == pytest.approx(float(np.mean(mlii)))
    assert qp["MLII"].std == pytest.approx(float(np.std(mlii, ddof=0)))

    # mixedsignals: uniform uses base fs (spf=1), expanded multiplies by spf.
    m_uni = wfdb.read_record("sample-data/mixedsignals", stop=200, layout="uniform")
    m_exp = wfdb.read_record("sample-data/mixedsignals", stop=200, layout="expanded")
    qu = signal_quality(m_uni)
    qe = signal_quality(m_exp)
    assert qu["II"].fs == pytest.approx(62.4725)
    assert qu["II"].n_samples == 200
    assert qe["II"].fs == pytest.approx(62.4725 * 4)
    assert qe["II"].n_samples == 800
    assert qe["ABP"].fs == pytest.approx(62.4725 * 2)
    assert qe["ABP"].n_samples == 400
    assert qe["Resp"].fs == pytest.approx(62.4725)
    assert qe["Resp"].n_samples == 200


def test_sample_data_all_gap_s00001_segmented_and_multirecord():
    """100% gap (~) multi-segment record works cleanly on modern and legacy APIs."""
    from wfdb.processing import QualityInterval, signal_quality

    path = "sample-data/multi-segment/s00001/s00001-2896-10-09-01-56"
    seg = wfdb.read_segments(path, layout="uniform")
    multi = wfdb.rdrecord(path, m2s=False)

    qs = signal_quality(
        seg,
        unit_limits={"mV": (-5.0, 5.0), "mmHg": (0.0, 200.0)},
        include_intervals=True,
    )
    qm = signal_quality(
        multi,
        unit_limits={"mV": (-5.0, 5.0), "mmHg": (0.0, 200.0)},
        include_intervals=True,
    )

    assert list(qs.keys()) == ["II", "V", "MCL1", "ABP"]
    assert qs == qm
    for ch, expected_unit in [
        ("II", "mV"),
        ("V", "mV"),
        ("MCL1", "mV"),
        ("ABP", "mmHg"),
    ]:
        q = qs[ch]
        assert q.n_samples == 7500
        assert q.n_valid == 0
        assert q.fs == 125.0
        assert q.units == expected_unit
        assert q.missing == 1.0
        assert q.flat == 0.0
        assert q.clipped == 0.0
        assert q.out_of_range == 0.0
        assert q.min is None
        assert q.max is None
        assert q.mean is None
        assert q.std is None
        assert q.intervals == {
            "missing": (QualityInterval(0, 7500, 0.0, 60.0),),
            "flat": (),
            "clipped": (),
            "out_of_range": (),
        }


def test_sample_data_multi_segment_parity_p000878_and_041s():
    """SegmentedRecordData and MultiRecord match; RecordData uses public metadata."""
    from wfdb.processing import signal_quality

    p_path = "sample-data/multi-segment/p000878/p000878-2137-10-26-16-57"
    rec_p = wfdb.read_record(p_path, stop=7500, kind="physical", layout="uniform")
    rec_d = wfdb.read_record(p_path, stop=7500, kind="digital", layout="uniform")
    seg_p = wfdb.read_segments(p_path, stop=7500, kind="physical", layout="uniform")
    seg_d = wfdb.read_segments(p_path, stop=7500, kind="digital", layout="uniform")
    multi_p = wfdb.rdrecord(p_path, sampto=7500, m2s=False, physical=True)

    kw = dict(unit_limits={"mV": (-5.0, 5.0), "NU": (0.0, 1.0)}, include_intervals=True)
    q_rp = signal_quality(rec_p, **kw)
    q_rd = signal_quality(rec_d, **kw)
    q_sp = signal_quality(seg_p, **kw)
    q_sd = signal_quality(seg_d, **kw)
    q_mp = signal_quality(multi_p, **kw)

    assert list(q_sp.keys()) == ["PLETH", "II", "V", "ABP"]
    expected_pleth_missing = float(np.isnan(rec_p.signals.values[:, 0]).mean())
    expected_ii_missing = float(np.isnan(rec_p.signals.values[:, 1]).mean())
    assert q_sp["PLETH"].missing == pytest.approx(expected_pleth_missing)
    assert q_sp["II"].missing == pytest.approx(expected_ii_missing)
    assert q_sp["V"].missing == 1.0
    assert q_sp["ABP"].missing == 1.0

    # Full parity across SegmentedRecordData (physical & digital) and MultiRecord.
    for other in (q_sd, q_mp):
        assert list(other.keys()) == list(q_sp.keys())
        for ch in q_sp:
            assert other[ch].n_samples == q_sp[ch].n_samples
            assert other[ch].n_valid == q_sp[ch].n_valid
            assert other[ch].fs == q_sp[ch].fs
            assert other[ch].units == q_sp[ch].units
            assert other[ch].missing == pytest.approx(q_sp[ch].missing)
            assert other[ch].flat == pytest.approx(q_sp[ch].flat)
            assert other[ch].clipped == pytest.approx(q_sp[ch].clipped)
            assert other[ch].out_of_range == (
                None
                if q_sp[ch].out_of_range is None
                else pytest.approx(q_sp[ch].out_of_range)
            )
            assert other[ch].intervals == q_sp[ch].intervals
            if q_sp[ch].n_valid > 0:
                assert other[ch].min == pytest.approx(q_sp[ch].min)
                assert other[ch].max == pytest.approx(q_sp[ch].max)
                assert other[ch].mean == pytest.approx(q_sp[ch].mean)
                assert other[ch].std == pytest.approx(q_sp[ch].std)

    # Flattened variable-layout physical RecordData disables clipped across all
    # channels while matching present channels on all other metrics/intervals,
    # and reflecting public metadata (units/out_of_range = None) for absent ones.
    for ch in ("PLETH", "II"):
        assert q_rp[ch].n_samples == q_sp[ch].n_samples
        assert q_rp[ch].n_valid == q_sp[ch].n_valid
        assert q_rp[ch].fs == q_sp[ch].fs
        assert q_rp[ch].units == q_sp[ch].units
        assert q_rp[ch].missing == pytest.approx(q_sp[ch].missing)
        assert q_rp[ch].flat == pytest.approx(q_sp[ch].flat)
        assert q_rp[ch].clipped is None
        assert q_rp[ch].intervals["clipped"] == ()
        assert q_rp[ch].out_of_range == pytest.approx(q_sp[ch].out_of_range)
        assert q_rp[ch].min == pytest.approx(q_sp[ch].min)
        assert q_rp[ch].max == pytest.approx(q_sp[ch].max)
        assert q_rp[ch].mean == pytest.approx(q_sp[ch].mean)
        assert q_rp[ch].std == pytest.approx(q_sp[ch].std)
        for iv_key in ("missing", "flat", "out_of_range"):
            assert q_rp[ch].intervals[iv_key] == q_sp[ch].intervals[iv_key]
    for ch in ("V", "ABP"):
        assert q_rp[ch].missing == 1.0
        assert q_rp[ch].flat == 0.0
        assert q_rp[ch].clipped is None
        assert q_rp[ch].out_of_range is None
        assert q_rp[ch].units is None
        assert q_rp[ch].intervals["missing"] == q_sp[ch].intervals["missing"]

    # Flattened variable-layout digital RecordData reports clipped=None honestly,
    # while preserving missing, flat, units, out_of_range, and valid stats.
    for ch in q_sp:
        assert q_rd[ch].clipped is None
        assert q_rd[ch].intervals["clipped"] == ()
        assert q_rd[ch].missing == pytest.approx(q_sp[ch].missing)
        assert q_rd[ch].flat == pytest.approx(q_sp[ch].flat)
        assert q_rd[ch].units == q_sp[ch].units
        if q_sp[ch].n_valid > 0:
            assert q_rd[ch].mean == pytest.approx(q_sp[ch].mean)
            assert q_rd[ch].std == pytest.approx(q_sp[ch].std)

    # Fixed layout expanded multi-frequency (physical and digital): 041s.
    f_path = "sample-data/multi-segment/041s/041s"
    f_rec_p = wfdb.read_record(f_path, kind="physical", layout="expanded")
    f_rec_d = wfdb.read_record(f_path, kind="digital", layout="expanded")
    f_seg_p = wfdb.read_segments(f_path, kind="physical", layout="expanded")
    f_seg_d = wfdb.read_segments(f_path, kind="digital", layout="expanded")
    f_multi = wfdb.rdrecord(f_path, m2s=False, smooth_frames=False)
    qf_rp = signal_quality(f_rec_p, include_intervals=True)
    qf_rd = signal_quality(f_rec_d, include_intervals=True)
    qf_sp = signal_quality(f_seg_p, include_intervals=True)
    qf_sd = signal_quality(f_seg_d, include_intervals=True)
    qf_multi = signal_quality(f_multi, include_intervals=True)
    assert qf_rp["III"].n_samples == 8000
    assert qf_rp["III"].fs == 500.0
    assert qf_rp["ABP"].n_samples == 2000
    assert qf_rp["ABP"].fs == 125.0
    for ch in qf_rp:
        for other in (qf_rd, qf_sp, qf_sd, qf_multi):
            assert other[ch].n_samples == qf_rp[ch].n_samples
            assert other[ch].fs == qf_rp[ch].fs
            assert other[ch].mean == pytest.approx(qf_rp[ch].mean)
            assert other[ch].std == pytest.approx(qf_rp[ch].std)
            assert other[ch].clipped == qf_rp[ch].clipped
            assert other[ch].intervals == qf_rp[ch].intervals


def test_sample_data_s25047_variable_layout_and_select_consistency():
    """Verify s25047 per-segment parity and RecordData/select() consistency."""
    from wfdb.processing import signal_quality

    path = "sample-data/multi-segment/s25047/s25047-2704-05-04-10-44"
    # Spans 3234460_0016 (no ABP), 3234460_0017 (ABP gain=1, base=0),
    # and 3234460_0018 (ABP gain=1.25, base=-100); II and V also change gain.
    start, stop = 445000, 450000
    rec_p = wfdb.read_record(
        path, start=start, stop=stop, kind="physical", layout="uniform"
    )
    rec_d = wfdb.read_record(
        path, start=start, stop=stop, kind="digital", layout="uniform"
    )
    seg_p = wfdb.read_segments(
        path, start=start, stop=stop, kind="physical", layout="uniform"
    )
    seg_d = wfdb.read_segments(
        path, start=start, stop=stop, kind="digital", layout="uniform"
    )
    multi_p = wfdb.rdrecord(path, sampfrom=start, sampto=stop, m2s=False, physical=True)
    multi_d = wfdb.rdrecord(
        path, sampfrom=start, sampto=stop, m2s=False, physical=False
    )

    kw = dict(unit_limits={"mmHg": (20.0, 200.0)}, include_intervals=True)
    rec_d2p = rec_d.to_physical()
    qp = signal_quality(rec_p, **kw)
    qd = signal_quality(rec_d, **kw)
    qd2p = signal_quality(rec_d2p, **kw)
    qsp = signal_quality(seg_p, **kw)
    qsd = signal_quality(seg_d, **kw)
    qmp = signal_quality(multi_p, **kw)
    qmd = signal_quality(multi_d, **kw)

    # SegmentedRecordData and MultiRecord (physical & digital) agree completely.
    assert qsp["ABP"].clipped == 0.0
    for ch in ("II", "V", "ABP"):
        assert qsp[ch].clipped is not None
        for other in (qsd, qmp, qmd):
            assert other[ch].clipped == pytest.approx(qsp[ch].clipped)
            assert other[ch].missing == pytest.approx(qsp[ch].missing)
            assert other[ch].flat == pytest.approx(qsp[ch].flat)
            assert other[ch].out_of_range == qsp[ch].out_of_range
            assert other[ch].units == qsp[ch].units
            assert other[ch].mean == pytest.approx(qsp[ch].mean)
            assert other[ch].std == pytest.approx(qsp[ch].std)
            assert other[ch].intervals == qsp[ch].intervals

        # Flattened variable-layout RecordData (physical, digital, or after
        # to_physical()) always reports clipped=None (no false positives on ABP).
        for flat_q in (qp, qd, qd2p):
            assert flat_q[ch].clipped is None
            assert flat_q[ch].intervals["clipped"] == ()
            assert flat_q[ch].missing == pytest.approx(qsp[ch].missing)
        assert qp[ch].flat == pytest.approx(qsp[ch].flat)
        assert qp[ch].out_of_range == qsp[ch].out_of_range
        assert qp[ch].units == qsp[ch].units
        assert qp[ch].mean == pytest.approx(qsp[ch].mean)
        assert qp[ch].std == pytest.approx(qsp[ch].std)

    # select() on flattened RecordData must never silently change clipped or metrics.
    qp_sel = signal_quality(rec_p.select(channel_names=["II", "V"]), **kw)
    qd_sel = signal_quality(rec_d.select(channel_names=["II", "V"]), **kw)
    qd2p_sel = signal_quality(rec_d2p.select(channel_names=["II", "V"]), **kw)
    for ch in ("II", "V"):
        assert qp_sel[ch] == qp[ch]
        assert qd_sel[ch] == qd[ch]
        assert qd2p_sel[ch] == qd2p[ch]

    # Intervals on SegmentedRecordData are relative to selection start (0), not 445000.
    assert qsp["ABP"].intervals["missing"][0].start == 0
    assert qsp["ABP"].intervals["missing"][0].stop == 445740 - 445000
    assert qsp["ABP"].intervals["missing"][0].start_time == 0.0

    # Segment 3234460_0001 has real clipped samples in II and V, and V is rescaled
    # from seg_gain=67 to layout_gain=86 in flattened digital reads.
    clip_start, clip_stop = 25740, 54377
    c_rec_p = wfdb.read_record(
        path, start=clip_start, stop=clip_stop, kind="physical", layout="uniform"
    )
    c_rec_d = wfdb.read_record(
        path, start=clip_start, stop=clip_stop, kind="digital", layout="uniform"
    )
    c_rec_d2p = c_rec_d.to_physical()
    c_seg_p = wfdb.read_segments(
        path, start=clip_start, stop=clip_stop, kind="physical", layout="uniform"
    )
    c_seg_d = wfdb.read_segments(
        path, start=clip_start, stop=clip_stop, kind="digital", layout="uniform"
    )
    c_multi_p = wfdb.rdrecord(
        path, sampfrom=clip_start, sampto=clip_stop, m2s=False, physical=True
    )
    c_multi_d = wfdb.rdrecord(
        path, sampfrom=clip_start, sampto=clip_stop, m2s=False, physical=False
    )
    qc_rp = signal_quality(c_rec_p, include_intervals=True)
    qc_rd = signal_quality(c_rec_d, include_intervals=True)
    qc_d2p = signal_quality(c_rec_d2p, include_intervals=True)
    qc_sp = signal_quality(c_seg_p, include_intervals=True)
    qc_sd = signal_quality(c_seg_d, include_intervals=True)
    qc_mp = signal_quality(c_multi_p, include_intervals=True)
    qc_md = signal_quality(c_multi_d, include_intervals=True)

    # Segmented and MultiRecord (physical & digital) detect exact clipping.
    assert qc_sp["II"].clipped > 0.0
    assert qc_sp["V"].clipped == pytest.approx(36 / (clip_stop - clip_start))
    assert qc_sp["ABP"].clipped == 0.0
    for ch in ("II", "V", "ABP"):
        for other in (qc_sd, qc_mp, qc_md):
            assert other[ch].clipped == pytest.approx(qc_sp[ch].clipped)
            assert other[ch].intervals["clipped"] == qc_sp[ch].intervals["clipped"]

    # Flattened variable-layout RecordData (physical, digital, to_physical(),
    # and select()) reports clipped=None consistently with zero false positives.
    qc_rp_sel = signal_quality(
        c_rec_p.select(channel_names=["II", "V"]), include_intervals=True
    )
    qc_rd_sel = signal_quality(
        c_rec_d.select(channel_names=["II", "V"]), include_intervals=True
    )
    qc_d2p_sel = signal_quality(
        c_rec_d2p.select(channel_names=["II", "V"]), include_intervals=True
    )
    for ch in ("II", "V", "ABP"):
        for flat_q in (qc_rp, qc_rd, qc_d2p):
            assert flat_q[ch].clipped is None
            assert flat_q[ch].intervals["clipped"] == ()
    for ch in ("II", "V"):
        assert qc_rp[ch].missing == pytest.approx(qc_sp[ch].missing)
        assert qc_rp[ch].flat == pytest.approx(qc_sp[ch].flat)
        assert qc_rp[ch].mean == pytest.approx(qc_sp[ch].mean)
        assert qc_rp[ch].std == pytest.approx(qc_sp[ch].std)
        assert qc_rp_sel[ch] == qc_rp[ch]
        assert qc_rd_sel[ch] == qc_rd[ch]
        assert qc_d2p_sel[ch] == qc_d2p[ch]


def test_record_data_edits_do_not_use_stale_segment_headers():
    """with_values, with_calibration, with_channels, and select respect live state."""
    from wfdb.processing import signal_quality

    p_path = "sample-data/multi-segment/p000878/p000878-2137-10-26-16-57"
    rec_p = wfdb.read_record(p_path, stop=7500, kind="physical", layout="uniform")

    # 1. with_values fills the entire ~ gap with valid samples -> missing must be 0.0.
    filled = np.linspace(0.0, 1.0, 7500, dtype=np.float64)[:, None] * np.ones((1, 4))
    edited_vals = rec_p.with_values(filled)
    q_filled = signal_quality(edited_vals, flat_duration=None)
    for ch in ("PLETH", "II", "V", "ABP"):
        assert q_filled[ch].missing == 0.0
        assert q_filled[ch].n_valid == 7500

    # 2. with_channels renames channels and overrides units.
    renamed = rec_p.with_channels(
        names=["P", "ECG_II", "ECG_V", "ART"],
        units=["V", "V", "V", "kPa"],
    )
    q_renamed = signal_quality(
        renamed, flat_duration=None, unit_limits={"V": (-10.0, 10.0)}
    )
    assert list(q_renamed.keys()) == ["P", "ECG_II", "ECG_V", "ART"]
    assert q_renamed["P"].units == "V"
    assert q_renamed["ART"].units == "kPa"
    assert q_renamed["P"].out_of_range is not None
    assert q_renamed["ART"].out_of_range is None

    # 3. with_calibration(mode="reinterpret") on flattened digital changes values.
    rec_d = wfdb.read_record(p_path, stop=7500, kind="digital", layout="uniform")
    orig_q = signal_quality(rec_d, flat_duration=None)
    reinterp = rec_d.with_calibration(
        adc_gain=[1.0, 1.0, 1.0, 1.0],
        baseline=[0, 0, 0, 0],
        mode="reinterpret",
    )
    q_reinterp = signal_quality(
        reinterp, flat_duration=None, limits={"PLETH": (-10.0, 10.0)}
    )
    assert q_reinterp["PLETH"].mean != pytest.approx(orig_q["PLETH"].mean)
    assert q_reinterp["PLETH"].out_of_range is not None

    # Reinterpreted then converted to physical must still reflect new calibration.
    q_reinterp_phys = signal_quality(reinterp.to_physical(), flat_duration=None)
    assert q_reinterp_phys["PLETH"].mean == pytest.approx(q_reinterp["PLETH"].mean)

    # 4. with_calibration(mode="rescale") on single-segment keeps physical stats.
    r100_d = wfdb.read_record(
        "sample-data/100", stop=500, kind="digital", layout="uniform"
    )
    q100_before = signal_quality(r100_d, flat_duration=None)
    r100_rescaled = r100_d.with_calibration(
        adc_gain=[400.0, 400.0], baseline=[0, 0], mode="rescale"
    )
    q100_after = signal_quality(r100_rescaled, flat_duration=None)
    assert q100_after["MLII"].mean == pytest.approx(q100_before["MLII"].mean, abs=1e-2)

    # 5. select() gives relative intervals starting at 0 (adjacent NaNs merge).
    sub = rec_p.select(start=3750, stop=7500, channel_names=["II"])
    q_sub = signal_quality(sub, flat_duration=None, include_intervals=True)["II"]
    assert q_sub.n_samples == 3750
    sub_vals = sub.signals.values[:, 0]
    expected_sub_missing = float(np.isnan(sub_vals).mean())
    first_valid_sub = int(np.flatnonzero(np.isfinite(sub_vals))[0])
    assert q_sub.missing == pytest.approx(expected_sub_missing)
    assert q_sub.intervals["missing"][0].start == 0
    assert q_sub.intervals["missing"][0].stop == first_valid_sub

    # 6. with_calibration(mode="rescale") on flattened multi-segment digital.
    rescaled_multi = rec_d.with_calibration(
        adc_gain=[50.0, 50.0, 50.0, 50.0],
        baseline=[0, 0, 0, 0],
        mode="rescale",
    )
    q_rescaled_multi = signal_quality(rescaled_multi, flat_duration=None)
    assert q_rescaled_multi["PLETH"].mean == pytest.approx(
        orig_q["PLETH"].mean, abs=0.02
    )


def test_cross_segment_flat_carryover_interval_merge_and_chan_stats():
    """Verify flat carry-over, O(1) interval merge, and Chan/Welford stats."""
    from wfdb.processing import QualityInterval, signal_quality

    # Segment 1: [5, 5], Segment 2: [5, 8], Segment 3: [7, 7], Segment 4: None (gap 2),
    # Segment 5: [7, 7]
    s1 = _make_record(
        p_signal=np.array([[5.0], [5.0]]), fs=10.0, sig_name=["S"], units=["mV"]
    )
    s2 = _make_record(
        p_signal=np.array([[5.0], [8.0]]), fs=10.0, sig_name=["S"], units=["mV"]
    )
    s3 = _make_record(
        p_signal=np.array([[7.0], [7.0]]), fs=10.0, sig_name=["S"], units=["mV"]
    )
    s5 = _make_record(
        p_signal=np.array([[7.0], [7.0]]), fs=10.0, sig_name=["S"], units=["mV"]
    )
    multi = MultiRecord(
        segments=[s1, s2, s3, None, s5],
        seg_len=[2, 2, 2, 2, 2],
        layout="fixed",
        fs=10.0,
        n_sig=1,
    )
    # min_run = 3 (0.3s * 10 Hz): [0, 3) crosses s1+s2; gap breaks [4, 6), [8, 10).
    q = signal_quality(
        multi, flat_duration=0.3, limits={"S": (0.0, 6.0)}, include_intervals=True
    )["S"]
    assert q.n_samples == 10
    assert q.n_valid == 8
    assert q.missing == pytest.approx(2 / 10)
    assert q.flat == pytest.approx(3 / 10)
    assert q.intervals["flat"] == (QualityInterval(0, 3, 0.0, 0.3),)
    assert q.intervals["missing"] == (QualityInterval(6, 8, 0.6, 0.8),)
    # OOR: index 3 (8.0) in s2, indices 4..5 (7.0, 7.0) in s3 -> MERGED into [3, 6)!
    # Plus indices 8..9 (7.0, 7.0) in s5.
    assert q.out_of_range == pytest.approx(5 / 10)
    assert q.intervals["out_of_range"] == (
        QualityInterval(3, 6, 0.3, 0.6),
        QualityInterval(8, 10, 0.8, 1.0),
    )

    # Adjacent distinct flat runs across segments stay separate (min_run = 2).
    s_a = _make_record(p_signal=np.array([[1.0], [1.0]]), fs=10.0, sig_name=["S"])
    s_b = _make_record(p_signal=np.array([[2.0], [2.0]]), fs=10.0, sig_name=["S"])
    multi_adj = MultiRecord(
        segments=[s_a, s_b], seg_len=[2, 2], layout="fixed", fs=10.0, n_sig=1
    )
    q_adj = signal_quality(multi_adj, flat_duration=0.2, include_intervals=True)["S"]
    assert q_adj.intervals["flat"] == (
        QualityInterval(0, 2, 0.0, 0.2),
        QualityInterval(2, 4, 0.2, 0.4),
    )

    # Three single-sample chunks forming a flat run of length 3.
    singles = [
        _make_record(p_signal=np.array([[4.0]]), fs=10.0, sig_name=["S"])
        for _ in range(3)
    ]
    multi_1 = MultiRecord(
        segments=singles, seg_len=[1, 1, 1], layout="fixed", fs=10.0, n_sig=1
    )
    q1 = signal_quality(multi_1, flat_duration=0.3, include_intervals=True)["S"]
    assert q1.flat == 1.0
    assert q1.intervals["flat"] == (QualityInterval(0, 3, 0.0, 0.3),)

    # Calibrated digital multi-segment: constant physical value stays flat.
    d1 = _make_record(
        d_signal=np.array([[100], [100]], dtype=np.int16),
        fs=10.0,
        sig_name=["S"],
        units=["mV"],
        fmt=["16"],
        adc_gain=[100.0],
        baseline=[0],
    )
    d2 = _make_record(
        d_signal=np.array([[200], [200]], dtype=np.int16),
        fs=10.0,
        sig_name=["S"],
        units=["mV"],
        fmt=["16"],
        adc_gain=[200.0],
        baseline=[0],
    )
    multi_cal = MultiRecord(
        segments=[d1, d2], seg_len=[2, 2], layout="fixed", fs=10.0, n_sig=1
    )
    q_cal = signal_quality(multi_cal, flat_duration=0.4, include_intervals=True)["S"]
    assert q_cal.flat == 1.0
    assert q_cal.mean == 1.0
    assert q_cal.std == 0.0
    assert q_cal.intervals["flat"] == (QualityInterval(0, 4, 0.0, 0.4),)

    # Chan/Welford precision with large offset and exact constant signal.
    offset = 1e9
    a = offset + np.array([1.0, 2.0, 3.0, 4.0])
    b = offset + np.array([5.0, 6.0, 7.0, 8.0, 9.0])
    combined = np.concatenate([a, b])
    multi_stats = MultiRecord(
        segments=[
            _make_record(p_signal=a[:, None], fs=10.0, sig_name=["S"]),
            _make_record(p_signal=b[:, None], fs=10.0, sig_name=["S"]),
        ],
        seg_len=[len(a), len(b)],
        layout="fixed",
        fs=10.0,
        n_sig=1,
    )
    qs = signal_quality(multi_stats, flat_duration=None)["S"]
    assert qs.mean == pytest.approx(float(np.mean(combined)), rel=1e-12)
    assert qs.std == pytest.approx(float(np.std(combined, ddof=0)), rel=1e-10)

    const_val = 1e12 + 0.1
    multi_const = MultiRecord(
        segments=[
            _make_record(p_signal=np.full((5, 1), const_val), fs=10.0, sig_name=["S"]),
            _make_record(p_signal=np.full((7, 1), const_val), fs=10.0, sig_name=["S"]),
        ],
        seg_len=[5, 7],
        layout="fixed",
        fs=10.0,
        n_sig=1,
    )
    qc = signal_quality(multi_const, flat_duration=None)["S"]
    assert qc.min == const_val
    assert qc.max == const_val
    assert qc.mean == const_val
    assert qc.std == 0.0


def test_multi_segment_partial_clipping_and_unit_limits_indeterminacy():
    """Partial applicability across valid segments returns None for clipped/OOR."""
    from wfdb.processing import signal_quality

    # Segment 1 has fmt="16" and units="mV"; Segment 2 has fmt=None and units="uV".
    s1 = _make_record(
        p_signal=np.array([[0.0], [1.0]]),
        fs=10.0,
        sig_name=["S"],
        units=["mV"],
        fmt=["16"],
        adc_gain=[200.0],
        baseline=[0],
    )
    s2 = _make_record(
        p_signal=np.array([[0.0], [100.0]]),
        fs=10.0,
        sig_name=["S"],
        units=["uV"],
        fmt=[None],
        adc_gain=[None],
        baseline=[None],
    )
    multi = MultiRecord(
        segments=[s1, s2], seg_len=[2, 2], layout="fixed", fs=10.0, n_sig=1
    )
    # Only "mV" in unit_limits -> partial applicability -> out_of_range=None.
    q_part = signal_quality(
        multi,
        flat_duration=None,
        unit_limits={"mV": (-5.0, 5.0)},
        include_intervals=True,
    )["S"]
    assert q_part.clipped is None
    assert q_part.out_of_range is None
    assert q_part.units is None  # mixed mV and uV
    assert q_part.intervals["clipped"] == ()
    assert q_part.intervals["out_of_range"] == ()

    # Both "mV" and "uV" in unit_limits -> applicable to every valid segment.
    q_both = signal_quality(
        multi,
        flat_duration=None,
        unit_limits={"mV": (-5.0, 5.0), "uV": (-50.0, 50.0)},
    )["S"]
    assert q_both.out_of_range == pytest.approx(1 / 4)


def test_multirecord_layout_inference_and_all_none_fixed():
    """MultiRecord with layout=None infers layout and supports all-None fixed."""
    from wfdb.processing import signal_quality

    # layout=None with seg_len[0] == 0 -> variable layout.
    layout_hdr = _make_record(
        fs=10.0, sig_name=["A", "B"], units=["mV", "mmHg"], n_sig=2, sig_len=0
    )
    seg1 = _make_record(
        p_signal=np.array([[1.0], [2.0]]), fs=10.0, sig_name=["B"], units=["mmHg"]
    )
    var_multi = MultiRecord(
        segments=[layout_hdr, None, seg1],
        seg_len=[0, 3, 2],
        layout=None,
        fs=10.0,
        n_sig=2,
    )
    qv = signal_quality(var_multi, flat_duration=None)
    assert list(qv.keys()) == ["A", "B"]
    assert qv["A"].missing == 1.0
    assert qv["A"].n_samples == 5
    assert qv["A"].units == "mV"
    assert qv["B"].missing == pytest.approx(3 / 5)
    assert qv["B"].mean == 1.5
    assert qv["B"].units == "mmHg"

    # Fixed layout with all None segments uses multi.sig_name.
    fixed_all_none = MultiRecord(
        segments=[None, None],
        seg_len=[3, 2],
        layout="fixed",
        fs=10.0,
        n_sig=2,
        sig_name=["X", "Y"],
    )
    qf = signal_quality(fixed_all_none, flat_duration=None)
    assert list(qf.keys()) == ["X", "Y"]
    assert qf["X"].missing == 1.0
    assert qf["X"].n_samples == 5
    assert qf["X"].clipped is None


def test_segmented_record_data_validation_and_zero_channels():
    """SegmentedRecordData validates ordering, non-overlap, bounds, and 0 channels."""
    from wfdb.processing import signal_quality

    seg = wfdb.read_segments(
        "sample-data/multi-segment/p000878/p000878-2137-10-26-16-57",
        stop=7500,
        layout="uniform",
    )

    # Zero-channel variable-layout SegmentedRecordData returns {}.
    zero_meta = replace(
        seg.metadata, channel_names=(), samples_per_frame=(), channels=()
    )
    zero_seg = replace(seg, metadata=zero_meta)
    assert signal_quality(zero_seg) == {}

    # Zero-channel fixed-layout SegmentedRecordData rejects segments with >0 channels,
    # while returning {} when all segments are gaps or 0-channel.
    fixed_seg = wfdb.read_segments(
        "sample-data/multi-segment/fixed1/v102s",
        stop=100,
        layout="uniform",
    )
    fixed_zero_meta = replace(
        fixed_seg.metadata, channel_names=(), samples_per_frame=(), channels=()
    )
    fixed_zero_bad = replace(fixed_seg, metadata=fixed_zero_meta)
    with pytest.raises(
        ValueError, match="Fixed-layout segment channel count must match master"
    ):
        signal_quality(fixed_zero_bad)

    fixed_zero_gaps = replace(
        fixed_zero_bad,
        segments=tuple(replace(s, data=None) for s in fixed_seg.segments),
    )
    assert signal_quality(fixed_zero_gaps) == {}

    # Unsorted segments -> ValueError.
    reversed_seg = replace(seg, segments=tuple(reversed(seg.segments)))
    with pytest.raises(ValueError):
        signal_quality(reversed_seg)

    # Overlapping segments -> ValueError.
    s0, s1 = seg.segments[0], seg.segments[1]
    overlapping = replace(
        seg,
        segments=(
            s0,
            SegmentData(s1.name, s0.master_stop - 10, s1.master_stop, None),
        ),
    )
    with pytest.raises(ValueError):
        signal_quality(overlapping)

    # Out-of-bounds segment -> ValueError.
    oob = replace(
        seg,
        segments=(SegmentData("~", 0, 8000, None),),
    )
    with pytest.raises(ValueError):
        signal_quality(oob)

    # SegmentData outside shifted selection start -> ValueError.
    shifted_sel = replace(
        seg,
        source_selection=SourceSelection(100, 7600, seg.source_selection.channels),
    )
    with pytest.raises(ValueError):
        signal_quality(shifted_sel)

    # Implicit uncovered gaps inside [source_selection.start, source_selection.stop)
    # merge cleanly with leading missing samples in segment 1.
    middle_only = replace(seg, segments=(seg.segments[1],))
    q_mid = signal_quality(middle_only, flat_duration=None, include_intervals=True)
    seg1_vals = seg.segments[1].data.signals.values[:, 0]
    first_valid_seg1 = int(np.flatnonzero(np.isfinite(seg1_vals))[0])
    assert q_mid["PLETH"].n_samples == 7500
    assert q_mid["PLETH"].intervals["missing"][0].start == 0
    assert q_mid["PLETH"].intervals["missing"][0].stop == 3750 + first_valid_seg1
    assert q_mid["PLETH"].intervals["missing"][-1].stop == 7500


def test_modern_digital_record_data_scalar_mask_and_nomask(tmp_path):
    """RecordData digital uses np.ma.getmaskarray safely for nomask and scalar True."""
    from wfdb.processing import signal_quality

    samples = np.array([10, 20, 30, 40], dtype="<i2")
    path = _write_single_segment_record(
        tmp_path,
        "digi_mask",
        [
            "digi_mask 1 100 4",
            "digi_mask.dat 16 10/mV 16 0 0 0 0 ECG",
        ],
        samples.tobytes(),
    )
    rec = wfdb.read_record(path, kind="digital", layout="uniform")
    assert rec.signals.values.mask is np.ma.nomask
    q_nomask = signal_quality(rec, flat_duration=None)["ECG"]
    assert q_nomask.missing == 0.0
    assert q_nomask.mean == pytest.approx(2.5)

    # Scalar mask=True via with_values marks all samples missing safely.
    all_masked = np.ma.array(np.zeros((4, 1), dtype=np.int16), mask=True)
    rec_all_masked = rec.with_values(all_masked)
    q_all = signal_quality(rec_all_masked, flat_duration=None, include_intervals=True)[
        "ECG"
    ]
    assert q_all.missing == 1.0
    assert q_all.n_valid == 0
    assert q_all.clipped == 0.0
    assert q_all.intervals["missing"][0].start == 0
    assert q_all.intervals["missing"][0].stop == 4


def test_zero_channel_record_data():
    """Zero-channel RecordData returns an empty dict."""
    from wfdb.processing import signal_quality

    seg = wfdb.read_segments(
        "sample-data/multi-segment/p000878/p000878-2137-10-26-16-57",
        stop=5750,
        channel_names=["II"],
        layout="uniform",
    )
    # Segment 3269321_0001 has only PLETH, so its RecordData has 0 selected channels.
    empty_rd = seg.segments[1].data
    assert isinstance(empty_rd, RecordData)
    assert empty_rd.metadata.n_signals == 0
    assert signal_quality(empty_rd) == {}


def test_with_channels_units_on_mixed_unit_variable_multirecord(tmp_path):
    """RecordData.with_channels(units=...) overrides mixed-unit variable segments."""
    from wfdb.processing import signal_quality

    _write_single_segment_record(
        tmp_path,
        "seg_mv",
        ["seg_mv 1 100 2", "seg_mv.dat 16 10/mV 16 0 0 0 0 ECG"],
        np.array([10, 20], dtype="<i2").tobytes(),
    )
    _write_single_segment_record(
        tmp_path,
        "seg_uv",
        ["seg_uv 1 100 2", "seg_uv.dat 16 10/uV 16 0 0 0 0 ECG"],
        np.array([10, 200], dtype="<i2").tobytes(),
    )
    (tmp_path / "mix_layout.hea").write_text(
        "mix_layout 1 100 0\n~ 0 10/mV 16 0 0 0 0 ECG\n", encoding="ascii"
    )
    (tmp_path / "mix.hea").write_text(
        "mix/3 1 100 4\nmix_layout 0\nseg_mv 2\nseg_uv 2\n", encoding="ascii"
    )

    rec = wfdb.read_record(tmp_path / "mix", kind="physical", layout="uniform")
    q_before = signal_quality(rec, flat_duration=None, unit_limits={"mV": (-5.0, 5.0)})[
        "ECG"
    ]
    assert q_before.units is None
    assert q_before.out_of_range is None

    edited = rec.with_channels(units=["mV"])
    q_after = signal_quality(
        edited, flat_duration=None, unit_limits={"mV": (-5.0, 5.0)}
    )["ECG"]
    assert q_after.units == "mV"
    # Physical values are [1.0, 2.0, 1.0, 20.0] -> 1 of 4 exceeds 5.0.
    assert q_after.out_of_range == pytest.approx(1 / 4)


def test_uncalibrated_all_gap_multirecord_parity(tmp_path):
    """Uncalibrated 100%-gap records handle clipped consistently across APIs."""
    from wfdb.processing import signal_quality

    # Fixed-layout 100%-gap slice from an uncalibrated multi-segment record.
    _write_single_segment_record(
        tmp_path,
        "u_seg",
        ["u_seg 1 100 4", "u_seg.dat 16 0/mV 12 0 0 0 0 ECG"],
        np.array([10, 20, 30, 40], dtype="<i2").tobytes(),
    )
    (tmp_path / "ufix.hea").write_text(
        "ufix/2 1 100 8\n~ 4\nu_seg 4\n", encoding="ascii"
    )
    rec_fp = wfdb.read_record(
        tmp_path / "ufix", stop=4, kind="physical", layout="uniform"
    )
    seg_fp = wfdb.read_segments(
        tmp_path / "ufix", stop=4, kind="physical", layout="uniform"
    )
    rec_fd = wfdb.read_record(
        tmp_path / "ufix", stop=4, kind="digital", layout="uniform"
    )
    seg_fd = wfdb.read_segments(
        tmp_path / "ufix", stop=4, kind="digital", layout="uniform"
    )
    q_rfp = signal_quality(rec_fp, flat_duration=None)["ECG"]
    q_sfp = signal_quality(seg_fp, flat_duration=None)["ECG"]
    q_rfd = signal_quality(rec_fd, flat_duration=None)["ECG"]
    q_sfd = signal_quality(seg_fd, flat_duration=None)["ECG"]
    assert q_rfp == q_sfp
    assert q_rfp.missing == 1.0
    assert q_rfp.clipped == 0.0
    assert q_rfp.units == "mV"
    assert q_rfd == q_sfd
    assert q_rfd.missing == 1.0
    assert q_rfd.clipped == 0.0
    assert q_rfd.units is None

    # Variable-layout 100%-gap uncalibrated record: SegmentedRecordData matches
    # MultiRecord (clipped=0.0, units="mV"); flattened RecordData drops metadata.
    (tmp_path / "uvar_layout.hea").write_text(
        "uvar_layout 1 100 0\n~ 0 0/mV 12 0 0 0 0 ECG\n", encoding="ascii"
    )
    (tmp_path / "uvar.hea").write_text(
        "uvar/2 1 100 10\nuvar_layout 0\n~ 10\n", encoding="ascii"
    )
    seg_vp = wfdb.read_segments(tmp_path / "uvar", kind="physical", layout="uniform")
    multi_vp = wfdb.rdrecord(str(tmp_path / "uvar"), m2s=False)
    rec_vp = wfdb.read_record(tmp_path / "uvar", kind="physical", layout="uniform")
    q_svp = signal_quality(seg_vp, flat_duration=None)["ECG"]
    q_mvp = signal_quality(multi_vp, flat_duration=None)["ECG"]
    q_rvp = signal_quality(rec_vp, flat_duration=None)["ECG"]
    assert q_svp == q_mvp
    assert q_svp.clipped == 0.0
    assert q_svp.units == "mV"
    assert q_rvp.missing == 1.0
    assert q_rvp.clipped is None
    assert q_rvp.units is None


def test_extreme_finite_values_no_runtime_warning_and_finite_stats():
    """Extreme finite values compute finite mean/std with zero RuntimeWarnings."""
    from wfdb.processing import signal_quality

    single = _make_record(
        p_signal=np.array([[1e308], [1e308], [5e307]], dtype=np.float64),
        fs=10.0,
        sig_name=["S"],
    )
    multi = MultiRecord(
        segments=[
            _make_record(
                p_signal=np.array([[1e308], [1e308]], dtype=np.float64),
                fs=10.0,
                sig_name=["S"],
            ),
            _make_record(
                p_signal=np.array([[5e307]], dtype=np.float64),
                fs=10.0,
                sig_name=["S"],
            ),
        ],
        seg_len=[2, 1],
        layout="fixed",
        fs=10.0,
        n_sig=1,
    )
    opp_sign = MultiRecord(
        segments=[
            _make_record(
                p_signal=np.array([[-1e308]], dtype=np.float64),
                fs=10.0,
                sig_name=["S"],
            ),
            _make_record(
                p_signal=np.array([[1e308]], dtype=np.float64),
                fs=10.0,
                sig_name=["S"],
            ),
        ],
        seg_len=[1, 1],
        layout="fixed",
        fs=10.0,
        n_sig=1,
    )

    dmax = float(np.finfo(np.float64).max)
    alt_sizes = [3, 2, 7, 8]
    alt_dbl_max = MultiRecord(
        segments=[
            _make_record(
                p_signal=np.full(
                    (sz, 1), (-1.0 if i % 2 == 0 else 1.0) * dmax, dtype=np.float64
                ),
                fs=10.0,
                sig_name=["S"],
            )
            for i, sz in enumerate(alt_sizes)
        ],
        seg_len=alt_sizes,
        layout="fixed",
        fs=10.0,
        n_sig=1,
    )

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        q1 = signal_quality(single, flat_duration=0.2)["S"]
        q2 = signal_quality(multi, flat_duration=0.2)["S"]
        q_opp = signal_quality(opp_sign, flat_duration=None)["S"]
        q_alt = signal_quality(alt_dbl_max, flat_duration=None)["S"]

    assert np.isfinite(q1.mean)
    assert np.isfinite(q1.std)
    assert q1.mean == pytest.approx(q2.mean, rel=1e-12)
    assert q1.std == pytest.approx(q2.std, rel=1e-12)
    assert q1.flat == pytest.approx(2 / 3)
    assert q2.flat == pytest.approx(2 / 3)
    assert q_opp.mean == 0.0
    assert q_opp.std == pytest.approx(1e308, rel=1e-12)
    assert math.isfinite(q_alt.mean)
    assert math.isfinite(q_alt.std)
    assert q_alt.mean == 0.0
    assert q_alt.std == pytest.approx(dmax, rel=1e-12)


def test_multirecord_digital_fixed1_mixed_calibration_and_validations():
    """MultiRecord covers physical=False, mixed cal/uncal, and layout checks."""
    from wfdb.processing import signal_quality

    # fixed1/v102s digital MultiRecord vs SegmentedRecordData parity.
    f_path = "sample-data/multi-segment/fixed1/v102s"
    m_dig = wfdb.rdrecord(f_path, m2s=False, physical=False)
    s_dig = wfdb.read_segments(f_path, kind="digital", layout="uniform")
    qm = signal_quality(m_dig, unit_limits={"mV": (-5.0, 5.0)}, include_intervals=True)
    qs = signal_quality(s_dig, unit_limits={"mV": (-5.0, 5.0)}, include_intervals=True)
    assert list(qm.keys()) == list(qs.keys())
    for ch in qs:
        assert qm[ch].missing == pytest.approx(qs[ch].missing)
        assert qm[ch].flat == pytest.approx(qs[ch].flat)
        assert qm[ch].clipped == pytest.approx(qs[ch].clipped)
        assert qm[ch].out_of_range == qs[ch].out_of_range
        assert qm[ch].mean == pytest.approx(qs[ch].mean)
        assert qm[ch].std == pytest.approx(qs[ch].std)
        assert qm[ch].intervals == qs[ch].intervals

    # Mixing physical + uncalibrated digital raises ValueError.
    seg_phys = _make_record(p_signal=np.array([[1.0], [2.0]]), fs=10.0, sig_name=["S"])
    seg_uncal = _make_record(
        d_signal=np.array([[100], [200]], dtype=np.int16),
        fs=10.0,
        sig_name=["S"],
        fmt=["16"],
    )
    mixed_phys_uncal = MultiRecord(
        segments=[seg_phys, seg_uncal], seg_len=[2, 2], layout="fixed", fs=10.0, n_sig=1
    )
    with pytest.raises(ValueError, match="uncalibrated"):
        signal_quality(mixed_phys_uncal, flat_duration=None)

    # Mixing calibrated digital + uncalibrated digital falls back to raw ADU.
    seg_cal = _make_record(
        d_signal=np.array([[300], [400]], dtype=np.int16),
        fs=10.0,
        sig_name=["S"],
        units=["mV"],
        fmt=["16"],
        adc_gain=[100.0],
        baseline=[0],
    )
    mixed_dig = MultiRecord(
        segments=[seg_cal, seg_uncal], seg_len=[2, 2], layout="fixed", fs=10.0, n_sig=1
    )
    q_adu = signal_quality(mixed_dig, flat_duration=None, limits={"S": (-5.0, 5.0)})[
        "S"
    ]
    assert q_adu.units is None
    assert q_adu.out_of_range is None
    assert q_adu.min == 100.0
    assert q_adu.max == 400.0
    assert q_adu.mean == pytest.approx(250.0)
    assert q_adu.clipped == 0.0

    # Validation: MultiRecord.sig_len != sum(seg_len) -> ValueError.
    bad_sig_len = MultiRecord(
        segments=[seg_phys],
        seg_len=[2],
        layout="fixed",
        fs=10.0,
        n_sig=1,
        sig_len=99,
    )
    with pytest.raises(ValueError, match="sig_len"):
        signal_quality(bad_sig_len)

    # Validation: layout="variable" with seg_len[0] != 0 -> ValueError.
    bad_var_seg0 = MultiRecord(
        segments=[seg_phys, seg_phys],
        seg_len=[2, 2],
        layout="variable",
        fs=10.0,
        n_sig=1,
    )
    with pytest.raises(ValueError, match="seg_len\\[0\\]"):
        signal_quality(bad_var_seg0)

    # Validation: fixed-layout segment with 0 channels raises ValueError.
    seg_2ch = _make_record(
        p_signal=np.array([[1.0, 2.0], [3.0, 4.0]]),
        fs=10.0,
        sig_name=["A", "B"],
    )
    seg_0ch = _make_record(
        p_signal=np.empty((2, 0), dtype=np.float64),
        fs=10.0,
        sig_name=[],
    )
    fixed_with_0ch = MultiRecord(
        segments=[seg_2ch, seg_0ch],
        seg_len=[2, 2],
        layout="fixed",
        fs=10.0,
        n_sig=2,
    )
    with pytest.raises(
        ValueError, match="Fixed-layout segment channel count must match master"
    ):
        signal_quality(fixed_with_0ch)

    # Validation: fixed-layout MultiRecord.n_sig != first segment -> ValueError.
    bad_fixed_nsig = MultiRecord(
        segments=[seg_phys],
        seg_len=[2],
        layout="fixed",
        fs=10.0,
        n_sig=2,
    )
    with pytest.raises(ValueError, match="n_sig"):
        signal_quality(bad_fixed_nsig)

    bad_fixed_0ch_first = MultiRecord(
        segments=[seg_0ch, seg_2ch],
        seg_len=[2, 2],
        layout="fixed",
        fs=10.0,
        n_sig=2,
    )
    with pytest.raises(ValueError, match="n_sig"):
        signal_quality(bad_fixed_0ch_first)

    for master_nsig in (None, 0):
        bad_fixed_0ch_then_2ch = MultiRecord(
            segments=[seg_0ch, seg_2ch],
            seg_len=[2, 2],
            layout="fixed",
            fs=10.0,
            n_sig=master_nsig,
        )
        with pytest.raises(
            ValueError, match="Fixed-layout segment channel count must match master"
        ):
            signal_quality(bad_fixed_0ch_then_2ch)

    # Legitimate 0-channel MultiRecord (fixed all-0ch / gaps, or variable 0ch master).
    for master_nsig in (None, 0):
        fixed_all_0ch = MultiRecord(
            segments=[seg_0ch, None, seg_0ch],
            seg_len=[2, 2, 2],
            layout="fixed",
            fs=10.0,
            n_sig=master_nsig,
        )
        assert signal_quality(fixed_all_0ch) == {}

    var_0ch_master = MultiRecord(
        segments=[
            _make_record(fs=10.0, sig_name=[], n_sig=0, sig_len=0),
            seg_2ch,
        ],
        seg_len=[0, 2],
        layout="variable",
        fs=10.0,
        n_sig=0,
    )
    assert signal_quality(var_0ch_master) == {}


def test_edge_cases_one_sided_lower_single_sample_masked_physical_and_var_dupes():
    """Cover lower-only limits, n==1, MaskedArray p_signal, and var dupes."""
    from wfdb.processing import QualityInterval, signal_quality

    # 1. One-sided lower bound (low, None) with inclusive edge.
    rec_low = _make_record(
        p_signal=np.array([[-1.0], [0.0], [5.0], [100.0]]),
        fs=10.0,
        sig_name=["S"],
    )
    q_low = signal_quality(
        rec_low, flat_duration=None, limits={"S": (0.0, None)}, include_intervals=True
    )["S"]
    assert q_low.out_of_range == pytest.approx(1 / 4)
    assert q_low.intervals["out_of_range"] == (QualityInterval(0, 1, 0.0, 0.1),)

    # 2. Single-sample channel (valid and NaN).
    rec_1v = _make_record(
        p_signal=np.array([[3.5]]),
        fs=10.0,
        sig_name=["S"],
        fmt=["16"],
        adc_gain=[100.0],
        baseline=[0],
    )
    q_1v = signal_quality(rec_1v, flat_duration=0.1, limits={"S": (0.0, 3.0)})["S"]
    assert q_1v.n_samples == 1
    assert q_1v.n_valid == 1
    assert q_1v.missing == 0.0
    assert q_1v.flat == 0.0
    assert q_1v.clipped == 0.0
    assert q_1v.out_of_range == 1.0
    assert q_1v.min == q_1v.max == q_1v.mean == 3.5
    assert q_1v.std == 0.0

    rec_1m = _make_record(p_signal=np.array([[np.nan]]), fs=10.0, sig_name=["S"])
    q_1m = signal_quality(rec_1m, flat_duration=0.1)["S"]
    assert q_1m.n_samples == 1
    assert q_1m.n_valid == 0
    assert q_1m.missing == 1.0
    assert q_1m.flat == 0.0
    assert q_1m.min is None

    # 3. Physical p_signal as MaskedArray respects both mask and NaN.
    p_masked = np.ma.array(
        np.array([[1.0], [2.0], [np.nan], [3.0]], dtype=np.float64),
        mask=np.array([[False], [True], [False], [False]]),
    )
    rec_pm = _make_record(p_signal=p_masked, fs=10.0, sig_name=["S"])
    q_pm = signal_quality(rec_pm, flat_duration=None, include_intervals=True)["S"]
    assert q_pm.missing == pytest.approx(2 / 4)
    assert q_pm.n_valid == 2
    assert q_pm.mean == pytest.approx(2.0)
    assert q_pm.intervals["missing"] == (QualityInterval(1, 3, 0.1, 0.3),)

    # 4. Duplicate channel names in a variable-layout MultiRecord map by occurrence.
    layout_hdr = _make_record(
        fs=10.0, sig_name=["ECG", "ECG"], units=["mV", "mV"], n_sig=2, sig_len=0
    )
    seg_both = _make_record(
        p_signal=np.array([[1.0, 10.0], [1.0, 10.0]]),
        fs=10.0,
        sig_name=["ECG", "ECG"],
        units=["mV", "mV"],
    )
    seg_one = _make_record(
        p_signal=np.array([[1.0], [3.0]]),
        fs=10.0,
        sig_name=["ECG"],
        units=["mV"],
    )
    var_dupes = MultiRecord(
        segments=[layout_hdr, seg_both, seg_one],
        seg_len=[0, 2, 2],
        layout="variable",
        fs=10.0,
        n_sig=2,
    )
    q_dup = signal_quality(var_dupes, flat_duration=0.3, include_intervals=True)
    assert list(q_dup.keys()) == ["ECG", "ECG_2"]
    assert q_dup["ECG"].missing == 0.0
    assert q_dup["ECG"].flat == pytest.approx(3 / 4)
    assert q_dup["ECG"].intervals["flat"] == (QualityInterval(0, 3, 0.0, 0.3),)
    assert q_dup["ECG_2"].missing == pytest.approx(2 / 4)
    assert q_dup["ECG_2"].mean == pytest.approx(10.0)
    assert q_dup["ECG_2"].intervals["missing"] == (QualityInterval(2, 4, 0.2, 0.4),)


def test_mixedsignals_expanded_digital_record_data():
    """RecordData with layout='expanded' and kind='digital' matches physical stats."""
    from wfdb.processing import signal_quality

    m_p = wfdb.read_record(
        "sample-data/mixedsignals", stop=200, kind="physical", layout="expanded"
    )
    m_d = wfdb.read_record(
        "sample-data/mixedsignals", stop=200, kind="digital", layout="expanded"
    )
    qp = signal_quality(m_p, include_intervals=True)
    qd = signal_quality(m_d, include_intervals=True)
    assert list(qp.keys()) == list(qd.keys())
    for ch in qp:
        assert qd[ch].n_samples == qp[ch].n_samples
        assert qd[ch].fs == qp[ch].fs
        assert qd[ch].missing == qp[ch].missing
        assert qd[ch].clipped == qp[ch].clipped
        assert qd[ch].mean == pytest.approx(qp[ch].mean)
        assert qd[ch].std == pytest.approx(qp[ch].std)
        assert qd[ch].intervals == qp[ch].intervals
