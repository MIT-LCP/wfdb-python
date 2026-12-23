"""Tests for wfdb.processing.signal_quality."""

from __future__ import annotations

import dataclasses
import datetime
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

import wfdb
from wfdb.io.headers import (
    MultiSegmentHeader,
    SegmentReference,
    SignalHeader,
    SingleSegmentHeader,
)
from wfdb.io.metadata import (
    ChannelMetadata,
    LogicalSignalMetadata,
    RecordMetadata,
    SignalStorageMetadata,
)
from wfdb.io.record import MultiRecord, Record, SourceSelection
from wfdb.io.segment_values import (
    SegmentData,
    SegmentedRecordData,
    SegmentedRecordMetadata,
)
from wfdb.io.signal_values import RecordData, UniformSignals
from wfdb.processing import QualityInterval, SignalQuality, signal_quality

_NONE4 = (None, None, None, None)
_EMPTY_IV = {"missing": (), "flat": (), "clipped": (), "out_of_range": ()}
_P000878 = "sample-data/multi-segment/p000878/p000878-2137-10-26-16-57"
_S25047 = "sample-data/multi-segment/s25047/s25047-2704-05-04-10-44"
_V102S = "sample-data/multi-segment/fixed1/v102s"


def _iv(a: int, b: int, fs: float = 10.0) -> QualityInterval:
    return QualityInterval(a, b, a / fs, b / fs)


def _read(path, kind: str = "physical", layout: str = "uniform", **kw):
    return wfdb.read_record(path, kind=kind, layout=layout, **kw)


def _segs(path, kind: str = "physical", layout: str = "uniform", **kw):
    return wfdb.read_segments(path, kind=kind, layout=layout, **kw)


def _sq(rec, ch: str = "S", **kw) -> SignalQuality:
    return signal_quality(rec, **kw)[ch]


def _sqi(rec, ch: str = "S", **kw) -> SignalQuality:
    return signal_quality(rec, include_intervals=True, **kw)[ch]


def _make_record_data(values, *, kind="physical", fs=100.0, **kw) -> RecordData:
    """Build an in-memory uniform RecordData for unit tests."""
    arr = np.ma.array(values) if kind == "digital" else np.asanyarray(values)
    n_frames, n_sig = arr.shape
    names = kw.get("names")
    names = [f"ch_{i}" for i in range(n_sig)] if names is None else names
    u, f, ar, az, ag, bl = (
        [None] * n_sig if kw.get(k) is None else kw[k]
        for k in ("units", "fmt", "adc_res", "adc_zero", "adc_gain", "baseline")
    )
    logs = tuple(
        LogicalSignalMetadata(names[i], u[i], ag[i], bl[i]) for i in range(n_sig)
    )
    chs = tuple(
        ChannelMetadata(
            logs[i],
            SignalStorageMetadata(None, f[i], 1, None, ar[i], az[i], None, None, None),
        )
        for i in range(n_sig)
    )
    rn = kw.get("record_name", "test")
    meta = RecordMetadata(
        rn, n_sig, n_frames, fs, None, None, (), logs, (f"{kind}_uniform",), chs
    )
    stub = SimpleNamespace(
        source_header=None, source_signal_header=None, source_selection=None
    )
    return RecordData._create(UniformSignals(arr, kind), meta, (), stub, None)


def _rec1d(vals, *, kind="physical", fs=10.0, name="S", **kw) -> RecordData:
    arr = np.asanyarray(vals)
    arr = arr[:, None] if arr.ndim == 1 else arr
    extra = {k: [v] for k, v in kw.items()}
    return _make_record_data(arr, kind=kind, fs=fs, names=[name], **extra)


def _dig1d(vals, *, dtype=np.int16, mask=False, **kw) -> RecordData:
    arr = vals if isinstance(vals, np.ma.MaskedArray) else np.array(vals, dtype)
    if mask is not False:
        arr = np.ma.array(arr, mask=mask)
    return _rec1d(arr, kind="digital", **kw)


def _seg(
    segments, *, layout="fixed", fs=10.0, names=None, channels=None, kind="physical"
) -> SegmentedRecordData:
    """Build an in-memory uniform SegmentedRecordData from (frames, RecordData|None)."""
    seg_objs: list[SegmentData] = []
    seg_refs = [SegmentReference("seg_layout", 0)] if layout == "variable" else []
    first = next((sd for _, sd in segments if sd is not None), None)
    if names is None:
        assert first is not None
        names = tuple(s.name for s in first.metadata.signals)
    if channels is None:
        channels = first.metadata.channels if first is not None else ()
    pos = 0
    for idx, (n_f, sd) in enumerate(segments):
        nm = "~" if sd is None else f"seg_{idx}"
        seg_objs.append(SegmentData(nm, pos, pos + n_f, sd))
        seg_refs.append(SegmentReference(nm, n_f))
        pos += n_f
    n_sig, tail = len(names), (None, None, None, None, ())
    master = MultiSegmentHeader(
        "seg_test", n_sig, fs, pos, *tail, len(seg_refs), tuple(seg_refs)
    )

    def _sh(c: ChannelMetadata) -> SignalHeader:
        lg, st = c.logical, c.storage
        return SignalHeader(
            lg.name,
            st.file_name,
            st.format,
            1,
            None,
            None,
            lg.adc_gain,
            lg.baseline,
            lg.units,
            st.adc_res,
            st.adc_zero,
            None,
            None,
            None,
        )

    chan_hdr = SingleSegmentHeader(
        "seg_layout", n_sig, fs, 0, *tail, tuple(_sh(c) for c in channels)
    )
    meta = SegmentedRecordMetadata(
        "seg_test", pos, fs, names, (1,) * n_sig, kind, "uniform", *tail, channels
    )
    sel = SourceSelection(0, pos, tuple(range(n_sig)))
    return SegmentedRecordData(master, chan_hdr, sel, tuple(seg_objs), meta)


def _write_rec(tmp_path, name, header_lines, raw_bytes):
    (tmp_path / f"{name}.dat").write_bytes(raw_bytes)
    (tmp_path / f"{name}.hea").write_text("\n".join(header_lines) + "\n", "ascii")
    return tmp_path / name


def _assert_opt(actual: float | None, expected: float | None) -> None:
    if expected is None:
        assert actual is None
    else:
        assert actual == pytest.approx(expected)


def _assert_quality_close(
    actual: SignalQuality, expected: SignalQuality, *, check_clipped: bool = True
) -> None:
    assert (actual.n_samples, actual.n_valid, actual.units) == (
        expected.n_samples,
        expected.n_valid,
        expected.units,
    )
    assert actual.fs == pytest.approx(expected.fs)
    fields = ("missing", "flat", "out_of_range", "min", "max", "mean", "std")
    for field in fields + (("clipped",) if check_clipped else ()):
        _assert_opt(getattr(actual, field), getattr(expected, field))
    if expected.intervals is not None:
        assert actual.intervals is not None
        keys = ("missing", "flat", "out_of_range") + (
            ("clipped",) if check_clipped else ()
        )
        assert all(actual.intervals[k] == expected.intervals[k] for k in keys)


def test_public_exports_and_dataclass_contracts():
    """Exports live in wfdb.processing without exposing the private module."""
    assert {"signal_quality", "SignalQuality", "QualityInterval"} <= set(
        wfdb.processing.__all__
    )
    assert "_signal_quality" not in wfdb.processing.__all__

    iv = QualityInterval(start=0, stop=10, start_time=0.0, stop_time=0.1)
    assert hasattr(QualityInterval, "__slots__")
    with pytest.raises(dataclasses.FrozenInstanceError):
        iv.start = 1

    q = SignalQuality(0.0, 0.0, 0.0, None, -1.0, 1.0, 0.0, 0.5, 10, 10, 100.0, "mV")
    assert q.intervals is None
    with pytest.raises(dataclasses.FrozenInstanceError):
        q.missing = 1.0

    import wfdb.processing._signal_quality as mod

    assert "matplotlib" not in vars(mod) and callable(signal_quality)


def test_invalid_record_types_and_legacy_objects_raise_type_error():
    """Unsupported types, legacy Record/MultiRecord, and Annotation raise TypeError."""
    legacy_rec = wfdb.rdrecord("sample-data/100", sampto=100)
    legacy_multi = wfdb.rdrecord(_V102S, m2s=False)
    ann = wfdb.rdann("sample-data/100", "atr", sampto=500)
    assert isinstance(legacy_rec, Record) and isinstance(legacy_multi, MultiRecord)
    assert isinstance(ann, wfdb.Annotation)
    bad = (None, 123, "sample-data/100", np.zeros((10, 1)), {"ECG": [1, 2, 3]})
    for obj in (*bad, legacy_rec, legacy_multi, ann):
        with pytest.raises(TypeError, match="RecordData.*SegmentedRecordData"):
            signal_quality(obj)


def test_invalid_parameters_and_zero_channel_validation():
    """Validate fs, flat_duration, clipped_samples, limits, and unit_limits."""
    rec = _rec1d(np.zeros(4), fs=100.0, name="ECG")
    nan, inf, td = float("nan"), float("inf"), datetime.timedelta

    for bad_fs in (None, 0, -100.0, nan, inf, -inf, True, False, "100"):
        with pytest.raises(ValueError):
            signal_quality(_rec1d(np.zeros(4), fs=bad_fs, name="ECG"))

    bad_flats = (0, -2.0, nan, inf, -inf, True, False, "2.0", td(0), td(seconds=-1))
    for bad_flat in bad_flats:
        with pytest.raises(ValueError):
            signal_quality(rec, flat_duration=bad_flat)

    bad_clips = (0, -1, -10, 1.5, 3.0, nan, inf, True, False, np.bool_(True), "3")
    for bad_clip in bad_clips:
        with pytest.raises(ValueError, match="clipped_samples"):
            signal_quality(rec, clipped_samples=bad_clip)

    bad_types = ([("ECG", (0, 1))], "ECG", 42, {("ECG",): (0, 1)})
    bad_b1 = ((None, None), (5.0, 1.0), (nan, 1.0), (0.0, inf), (-inf, 1.0))
    bad_b2 = ((True, 1.0), (0.0, False), ("0", 1.0), "ab", b"ab")
    bad_b3 = ((1.0,), (1.0, 2.0, 3.0), 5.0, {1.0, 2.0})
    bad_vals = ({"": (0.0, 1.0)}, *({"ECG": b} for b in (*bad_b1, *bad_b2, *bad_b3)))
    for param in ("limits", "unit_limits"):
        for bad in bad_types:
            with pytest.raises(TypeError):
                signal_quality(rec, **{param: bad})
        for bad in bad_vals:
            with pytest.raises(ValueError):
                signal_quality(rec, **{param: bad})

    zero = _make_record_data(np.empty((4, 0)), fs=100.0, names=[])
    assert signal_quality(zero) == {}
    with pytest.raises(ValueError):
        signal_quality(zero, flat_duration=-1.0)
    with pytest.raises(ValueError):
        signal_quality(zero, clipped_samples=0)
    with pytest.raises(TypeError):
        signal_quality(zero, limits=[("ECG", (0, 1))])


def test_write_signals_natural_extrema_not_flagged_as_clipped(tmp_path):
    """Auto-scaled write_signals hits -32767 once; default clipped_samples skips it."""
    x = np.random.default_rng(0).normal(0, 1, 1000)
    path = tmp_path / "gaussian"
    wfdb.write_signals(
        path,
        x[:, None],
        fs=100,
        kind="physical",
        formats="16",
        channel_names=["ECG"],
        units=["mV"],
    )
    rec_p, rec_d = _read(path, "physical"), _read(path, "digital")
    raw = np.ma.getdata(rec_d.signals.values[:, 0])
    assert int(np.count_nonzero(raw <= -32767)) == 1
    for rec in (rec_p, rec_d):
        q = _sqi(rec, "ECG")
        assert q.clipped == 0.0 and q.intervals["clipped"] == ()
        assert _sq(rec, "ECG", clipped_samples=1).clipped == pytest.approx(1 / 1000)


@pytest.mark.parametrize(
    ("samples", "kw", "exp_c", "exp_iv"),
    [
        ([-127, 0, -127, -127, 0, 127, 127, 0], {}, 0.0, ()),
        (
            [0, -127, -127, -127, 0, 127, 127, 127, 127, 0],
            {},
            0.7,
            (_iv(1, 4), _iv(5, 9)),
        ),
        ([-127, 127, -127, 127, -127], {}, 0.0, ()),
        (
            [-127, 127, -127],
            {"clipped_samples": 1},
            1.0,
            (_iv(0, 1), _iv(1, 2), _iv(2, 3)),
        ),
        ([-127, -127, -127, 127, 127, 127], {}, 1.0, (_iv(0, 3), _iv(3, 6))),
        ([-127, -127, -127, 127, 127], {}, 3 / 5, (_iv(0, 3),)),
        ([-127, -127, -127, 127, 127, 127], {"clipped_samples": None}, None, ()),
        ([-127, -127, 0], {"clipped_samples": np.int64(2)}, 2 / 3, (_iv(0, 2),)),
    ],
)
def test_clipped_runs_separate_rails_steps_and_disable(samples, kw, exp_c, exp_iv):
    """Verify clipped_samples runs on separate rails, steps, None, 1, and np.int64."""
    rec = _dig1d(samples, units="mV", fmt="80", adc_gain=10.0, baseline=0)
    q = _sqi(rec, flat_duration=None, **kw)
    _assert_opt(q.clipped, exp_c)
    assert q.intervals["clipped"] == exp_iv


def test_clipped_degenerate_low_eq_high_and_float64_rounding_bounds():
    """Verify low==high and low<high rounding to same float64 avoid double count."""
    q_deg = _sqi(
        _dig1d([127, 127, 127], fmt="80", adc_res=8, adc_zero=255), flat_duration=None
    )
    assert q_deg.clipped == 1.0 and q_deg.intervals["clipped"] == (_iv(0, 3),)

    # Physical low < high rounding to same float64: rails stay separate.
    hi = 2.0 * (2**60)
    vals = [0.0, 0.0, 0.0, hi, hi, hi]
    rec_r = _rec1d(vals, adc_res=2, adc_zero=2**60, adc_gain=1.0, baseline=0)
    q_r = _sqi(rec_r, flat_duration=None)
    assert q_r.clipped == 1.0 and q_r.intervals["clipped"] == (_iv(0, 3), _iv(3, 6))


def test_clipped_cross_segment_carryover_gaps_and_fixed_layout_parity(tmp_path):
    """Clipped runs carry across contiguous segments, break on gaps, and match flat."""
    s1 = np.array([-127, -127, -128, -127, -127, 127, 127], np.int8)
    s2 = np.array([127, 127, 0, -127, -127, -127], np.int8)
    for nm, vals in (("cseg1", s1), ("cseg2", s2)):
        raw = (vals.astype(np.int16) + 128).astype(np.uint8).tobytes()
        hdr = [f"{nm} 1 10 {len(vals)}", f"{nm}.dat 80 10/mV 8 0 0 0 0 ECG"]
        _write_rec(tmp_path, nm, hdr, raw)
    (tmp_path / "cmulti.hea").write_text(
        "cmulti/2 1 10 13\ncseg1 7\ncseg2 6\n", "ascii"
    )
    for fn in (_read, _segs):
        for kind in ("physical", "digital"):
            q = _sqi(fn(tmp_path / "cmulti", kind), "ECG", flat_duration=None)
            assert (q.missing, q.clipped) == (
                pytest.approx(1 / 13),
                pytest.approx(7 / 13),
            )
            assert q.intervals["clipped"] == (_iv(5, 9), _iv(10, 13))

    (tmp_path / "cgap.hea").write_text(
        "cgap/3 1 10 15\ncseg1 7\n~ 2\ncseg2 6\n", "ascii"
    )
    for kind in ("physical", "digital"):
        qg = _sqi(_segs(tmp_path / "cgap", kind), "ECG", flat_duration=None)
        assert qg.clipped == pytest.approx(3 / 15)
        assert qg.intervals["clipped"] == (_iv(12, 15),)

    lo2, hi2 = _dig1d([-127] * 2, fmt="80"), _dig1d([127] * 2, fmt="80")
    lo3, hi3 = _dig1d([-127] * 3, fmt="80"), _dig1d([127] * 3, fmt="80")
    one, miss = _dig1d([127], fmt="80"), _dig1d([0, 0], fmt="80", mask=True)
    cases = [
        ([(2, lo2), (2, hi2)], 0.0, ()),
        ([(3, lo3), (3, hi3)], 1.0, (_iv(0, 3), _iv(3, 6))),
        ([(1, one)] * 3, 1.0, (_iv(0, 3),)),
        ([(2, hi2), (2, miss), (2, hi2)], 0.0, ()),
        ([(3, hi3), (2, miss)], 3 / 5, (_iv(0, 3),)),
    ]
    for segs, exp_c, exp_iv in cases:
        q = _sqi(_seg(segs, kind="digital"), flat_duration=None)
        assert q.clipped == pytest.approx(exp_c) and q.intervals["clipped"] == exp_iv


def test_channel_key_disambiguation_and_order():
    sig = np.column_stack([np.arange(4.0), np.arange(4.0) + 10, np.arange(4.0) + 20])
    res = signal_quality(
        _make_record_data(sig, fs=10.0, names=["ECG", "ECG", "ECG_2"]),
        flat_duration=None,
    )
    assert list(res) == ["ECG", "ECG_3", "ECG_2"]
    assert (res["ECG"].min, res["ECG_3"].min, res["ECG_2"].min) == (0.0, 10.0, 20.0)
    assert list(
        signal_quality(_make_record_data(sig, fs=10.0, names=[None, "", "ch_0"]))
    ) == ["ch_0", "ch_1", "ch_0_2"]
    assert list(
        signal_quality(_make_record_data(sig, fs=10.0, names=["A_2", "A", "A"]))
    ) == ["A_2", "A", "A_3"]


def test_zero_samples_single_sample_and_all_missing_semantics():
    cfg = dict(name="ECG", units="mV", fmt="16", adc_gain=200.0, baseline=0)
    empty = _rec1d(np.empty((0, 1)), fs=100.0, **cfg)
    assert _sqi(empty, "ECG", limits={"ECG": (-5.0, 5.0)}) == SignalQuality(
        *_NONE4, *_NONE4, 0, 0, 100.0, "mV", _EMPTY_IV
    )

    rec_1v = _rec1d([32767.0 / 100.0], fmt="16", adc_gain=100.0, baseline=0)
    q_1v = _sq(rec_1v, flat_duration=0.1, limits={"S": (0.0, 3.0)})
    exp_1v = SignalQuality(
        0.0, 0.0, 0.0, 1.0, 327.67, 327.67, 327.67, 0.0, 1, 1, 10.0, None
    )
    _assert_quality_close(q_1v, exp_1v)
    assert _sq(rec_1v, clipped_samples=1).clipped == 1.0
    assert _sq(_rec1d([np.nan]), flat_duration=0.1) == SignalQuality(
        1.0, 0.0, None, None, *_NONE4, 1, 0, 10.0, None
    )

    all_nan = _rec1d([np.nan, np.inf, -np.inf], **cfg)
    exp_iv = {**_EMPTY_IV, "missing": (_iv(0, 3),)}
    q_nan = _sqi(all_nan, "ECG", flat_duration=0.2, limits={"ECG": (-5.0, 5.0)})
    assert q_nan == SignalQuality(1.0, 0.0, 0.0, 0.0, *_NONE4, 3, 0, 10.0, "mV", exp_iv)
    q_off = _sq(all_nan, "ECG", flat_duration=None, clipped_samples=None)
    assert q_off.flat is None and q_off.clipped is None

    # Physical MaskedArray respects both mask and NaN; read-only input never mutates.
    pm = np.ma.array(
        [[1.0], [2.0], [np.nan], [3.0]], mask=[[False], [True], [False], [False]]
    )
    q_pm = _sqi(_make_record_data(pm, fs=10.0, names=["S"]), flat_duration=None)
    assert q_pm.n_valid == 2 and [q_pm.missing, q_pm.mean] == pytest.approx([0.5, 2.0])
    assert q_pm.intervals["missing"] == (_iv(1, 3),)

    ro = np.array([[0.0], [1.0], [2.0], [3.0]], dtype=np.float64)
    ro.setflags(write=False)
    rec_ro = _rec1d(ro, fmt="16", adc_gain=100.0, baseline=0)
    q_ro = _sq(rec_ro, limits={"S": (0.0, 2.0)})
    assert q_ro.out_of_range == pytest.approx(0.25) and q_ro.clipped == 0.0


def test_flat_detection_rounding_timedelta_and_separate_adjacent_runs():
    # 0.14 * 100.0 == 14.000000000000002 -> requires 14 samples, not 15.
    vals = np.concatenate([np.full(14, 1.5), np.arange(6, dtype=np.float64)])
    q = _sqi(_rec1d(vals, fs=100.0), flat_duration=0.14)
    assert q.flat == pytest.approx(14 / 20)
    assert q.intervals["flat"] == (_iv(0, 14, 100.0),)

    # Non-integer exact product -> ceil (0.01 * 250 = 2.5 -> 3).
    q2 = _sqi(_rec1d([1.0, 1.0, 2.0, 2.0, 2.0, 3.0], fs=250.0), flat_duration=0.01)
    assert q2.flat == pytest.approx(3 / 6)
    assert q2.intervals["flat"] == (_iv(2, 5, 250.0),)

    # Clamped to min_run >= 2; timedelta matches float.
    rec3 = _rec1d([1.0, 2.0, 2.0, 3.0], fs=100.0)
    qf = _sqi(rec3, flat_duration=0.001)
    qtd = _sqi(rec3, flat_duration=datetime.timedelta(milliseconds=1))
    assert qf == qtd and qf.flat == pytest.approx(0.5)
    assert qf.intervals["flat"] == (_iv(1, 3, 100.0),)

    # Distinct adjacent runs stay separate; NaN breaks runs; -0.0 == 0.0; None & 1e308.
    rec4 = _rec1d([0.0, -0.0, 0.0, 2.0, 2.0, np.nan, 2.0, 2.0])
    q4 = _sqi(rec4, flat_duration=0.2)
    assert q4.missing == pytest.approx(1 / 8) and q4.flat == pytest.approx(7 / 8)
    assert q4.intervals["flat"] == (_iv(0, 3), _iv(3, 5), _iv(6, 8))
    q_none = _sqi(rec4, flat_duration=None)
    assert q_none.flat is None and q_none.intervals["flat"] == ()
    q_huge = _sqi(rec4, flat_duration=1e308)
    assert q_huge.flat == 0.0 and q_huge.intervals["flat"] == ()


def test_clipped_bounds_intersection_int64_precision_and_overlap():
    # Format 212 [-2047, 2047] & adc_res=11, adc_zero=1024 [0, 2047] -> [0, 2047].
    vals = [-2048, 0, 1, 1024, 2046, 2047, 2047, 2047]
    cfg = dict(
        name="MLII",
        units="mV",
        fmt="212",
        adc_res=11,
        adc_zero=1024,
        adc_gain=200.0,
        baseline=1024,
    )
    rec = _dig1d(vals, mask=[True] + [False] * 7, **cfg)
    q = _sqi(rec, "MLII", flat_duration=0.3, limits={"MLII": (-5.0, 5.0)})
    assert [q.missing, q.clipped, q.flat, q.out_of_range] == pytest.approx(
        [1 / 8, 3 / 8, 3 / 8, 6 / 8]
    )
    assert q.intervals["clipped"] == (_iv(5, 8),) and q.intervals["flat"] == (
        _iv(5, 8),
    )

    q1 = _sqi(rec, "MLII", flat_duration=0.3, clipped_samples=1)
    assert q1.clipped == pytest.approx(4 / 8)
    assert q1.intervals["clipped"] == (_iv(1, 2), _iv(5, 8))

    # Format 8 (no missing marker) and exact int64 precision (adc_res=64).
    rec8 = _dig1d([-(2**31)] * 3 + [0, 2**31 - 1], dtype=np.int32, fmt="8")
    q8 = _sq(rec8, flat_duration=None)
    assert q8.missing == 0.0 and q8.clipped == pytest.approx(3 / 5) and q8.units is None

    lo64, hi64 = -(2**63), 2**63 - 1
    d64 = [lo64, lo64, lo64, lo64 + 1, hi64 - 1, hi64]
    rec64 = _dig1d(d64, dtype=np.int64, adc_res=64, adc_zero=0)
    assert _sq(rec64, flat_duration=None).clipped == pytest.approx(3 / 6)
    q64_1 = _sq(rec64, flat_duration=None, clipped_samples=1)
    assert q64_1.clipped == pytest.approx(4 / 6)

    # Disjoint format + ADC bounds -> clipped=None.
    rec_dis = _dig1d([0, 1, 2], fmt="80", adc_res=8, adc_zero=5000)
    assert _sq(rec_dis, flat_duration=None).clipped is None


def test_out_of_range_precedence_case_sensitivity_v_collision_and_edges():
    """Verify limits precedence, case sensitivity, edges, and 'V' collision."""
    sig = np.column_stack(
        [
            [-1.5, -1.0, 0.0, 1.0, 1.5],
            [-1.5, -1.0, 0.0, 1.0, 1.5],
            [0.0, 50.0, 100.0, 200.0, 250.0],
            [-2.0, -1.0, 0.0, 1.0, 2.0],
        ]
    )
    rec = _make_record_data(
        sig, fs=10.0, names=["ECG", "ECG", "ABP", "V"], units=["mV", "mV", "mmHg", "mV"]
    )
    lims = {"ECG": (-1.0, 1.0), "ECG_2": (-2.0, 1.0), "abp": (0.0, 100.0)}
    ulims = {
        "mV": (-0.5, 0.5),
        "mmHg": (None, 200.0),
        "MMHG": (0.0, 10.0),
        "V": (-100.0, 100.0),
    }
    res = signal_quality(
        rec, flat_duration=None, limits=lims, unit_limits=ulims, include_intervals=True
    )
    assert res["ECG"].out_of_range == pytest.approx(2 / 5)
    assert res["ECG"].intervals["out_of_range"] == (_iv(0, 1), _iv(4, 5))
    assert res["ECG_2"].out_of_range == pytest.approx(1 / 5)
    assert res["ABP"].out_of_range == pytest.approx(1 / 5)
    assert res["V"].out_of_range == pytest.approx(4 / 5)  # "V" name != unit "V"

    res_raw = signal_quality(rec, flat_duration=None, limits={"ECG": (-1.0, 1.0)})
    assert res_raw["ECG"].out_of_range == pytest.approx(2 / 5)
    assert res_raw["ECG_2"].out_of_range == pytest.approx(2 / 5)
    assert res_raw["ABP"].out_of_range is None

    q_low = _sqi(
        _rec1d([-1.0, 0.0, 5.0, 100.0]), flat_duration=None, limits={"S": (0.0, None)}
    )
    assert q_low.out_of_range == pytest.approx(0.25)
    assert q_low.intervals["out_of_range"] == (_iv(0, 1),)


def test_uncalibrated_record_data_physical_digital_parity(tmp_path):
    """Uncalibrated channels match on clipped in physical and digital reads."""
    samples = np.array([-32768, -2048, -2048, -2048, -100, 0, 2047, 2047], dtype="<i2")
    hdr = ["uncal 1 100 8", "uncal.dat 16 0/mV 12 0 0 0 0 ECG"]
    path = _write_rec(tmp_path, "uncal", hdr, samples.tobytes())
    rp, rd = _read(path, "physical"), _read(path, "digital")
    assert rp.metadata.signals[0].adc_gain is None
    assert rd.metadata.signals[0].adc_gain is None
    qp = _sq(rp, "ECG", flat_duration=None, limits={"ECG": (-5.0, 5.0)})
    qd = _sq(rd, "ECG", flat_duration=None, limits={"ECG": (-5.0, 5.0)})
    assert (qp.missing, qd.missing) == (pytest.approx(1 / 8), pytest.approx(1 / 8))
    assert (qp.clipped, qd.clipped) == (pytest.approx(3 / 8), pytest.approx(3 / 8))
    assert (qd.units, qd.out_of_range, qd.min, qd.max) == (None, None, -2048.0, 2047.0)
    assert qp.units == "mV" and qp.min == pytest.approx(-2048 / 200.0)
    assert qp.max == pytest.approx(2047 / 200.0)


def test_sample_data_binformats_clipped_runs_vs_single_sample():
    """binformats has isolated rail hits (clipped_samples=1) but zero runs >= 3."""
    bf_p = _read("sample-data/binformats", "physical")
    bf_d = _read("sample-data/binformats", "digital")
    qp3 = signal_quality(bf_p, flat_duration=None)
    qd3 = signal_quality(bf_d, flat_duration=None)
    qp1 = signal_quality(bf_p, flat_duration=None, clipped_samples=1)
    qd1 = signal_quality(bf_d, flat_duration=None, clipped_samples=1)
    assert list(qp3) == list(qd3)
    exp1 = {
        "sig 3, fmt 80": 4 / 499,
        "sig 6, fmt 310": 1 / 499,
        "sig 7, fmt 311": 1 / 499,
    }
    for ch in qp3:
        assert qp3[ch].clipped == 0.0 and qd3[ch].clipped == 0.0
        assert qp1[ch].clipped == pytest.approx(exp1.get(ch, 0.0))
        assert qd1[ch].clipped == pytest.approx(exp1.get(ch, 0.0))


def test_sample_data_single_segment_formats_and_annotation_intervals():
    """Verify 100, mixedsignals, a103l, flac_3_constant, and n8_evoked_raw_95_F1_R9."""
    r_p = _read("sample-data/100", "physical", stop=2000)
    r_d = _read("sample-data/100", "digital", stop=2000)
    before = r_p.signals.values.copy()
    qp = signal_quality(r_p, unit_limits={"mV": (-0.5, 0.5)}, include_intervals=True)
    qd = signal_quality(r_d, unit_limits={"mV": (-0.5, 0.5)}, include_intervals=True)
    assert np.array_equal(r_p.signals.values, before) and list(qp) == ["MLII", "V5"]
    for ch in ("MLII", "V5"):
        assert (qp[ch].n_samples, qp[ch].n_valid, qp[ch].fs, qp[ch].units) == (
            2000,
            2000,
            360.0,
            "mV",
        )
        assert type(qp[ch].min) is float and type(qp[ch].std) is float
        _assert_quality_close(qd[ch], qp[ch])
    mlii = r_p.signals.values[:, 0]
    assert qp["MLII"].min == pytest.approx(float(np.min(mlii)))
    assert qp["MLII"].max == pytest.approx(float(np.max(mlii)))
    assert qp["MLII"].mean == pytest.approx(float(np.mean(mlii)))
    assert qp["MLII"].std == pytest.approx(float(np.std(mlii, ddof=0)))
    oor = qp["MLII"].intervals["out_of_range"]
    starts = np.array([iv.start for iv in oor], np.int64)
    ann = wfdb.Annotation("100", "sq", starts, ["~"] * len(oor), fs=qp["MLII"].fs)
    assert len(oor) > 0 and len(ann.sample) == len(oor)

    # mixedsignals: uniform vs expanded, physical vs digital.
    qu = signal_quality(_read("sample-data/mixedsignals", stop=200))
    m_ep = _read("sample-data/mixedsignals", "physical", "expanded", stop=200)
    m_ed = _read("sample-data/mixedsignals", "digital", "expanded", stop=200)
    qep = signal_quality(m_ep, include_intervals=True)
    qed = signal_quality(m_ed, include_intervals=True)
    assert (qu["II"].fs, qu["II"].n_samples) == (pytest.approx(62.4725), 200)
    assert (qep["II"].fs, qep["II"].n_samples) == (pytest.approx(62.4725 * 4), 800)
    assert (qep["ABP"].fs, qep["ABP"].n_samples) == (pytest.approx(62.4725 * 2), 400)
    assert (qep["Resp"].fs, qep["Resp"].n_samples) == (pytest.approx(62.4725), 200)
    for ch in qep:
        _assert_quality_close(qed[ch], qep[ch])

    # a103l (16+24 .mat), flac_3_constant (fmt 508 FLAC), n8_evoked (fmt 24, unnamed).
    extra = [
        ("sample-data/a103l", 2000, ["II", "V", "PLETH"]),
        ("sample-data/flac_3_constant", 1000, ["col 0", "col 1", "col 2"]),
        ("sample-data/n8_evoked_raw_95_F1_R9", 1000, ["ch_0", "ch_1"]),
    ]
    for path, stop, keys in extra:
        sp = signal_quality(_read(path, "physical", stop=stop), include_intervals=True)
        sd = signal_quality(_read(path, "digital", stop=stop), include_intervals=True)
        assert list(sp) == keys
        for ch in keys:
            _assert_quality_close(sd[ch], sp[ch])
        if path.endswith("flac_3_constant"):
            assert all(sp[ch].flat == 1.0 and sp[ch].std == 0.0 for ch in keys)


def test_sample_data_all_gap_s00001_segmented():
    """100% gap (~) multi-segment SegmentedRecordData reports expected metrics."""
    seg = _segs("sample-data/multi-segment/s00001/s00001-2896-10-09-01-56")
    ul = {"mV": (-5.0, 5.0), "mmHg": (0.0, 200.0)}
    qs = signal_quality(seg, unit_limits=ul, include_intervals=True)
    assert list(qs) == ["II", "V", "MCL1", "ABP"]
    iv = {**_EMPTY_IV, "missing": (_iv(0, 7500, 125.0),)}
    for ch, unit in [("II", "mV"), ("V", "mV"), ("MCL1", "mV"), ("ABP", "mmHg")]:
        exp = SignalQuality(1.0, 0.0, 0.0, 0.0, *_NONE4, 7500, 0, 125.0, unit, iv)
        assert qs[ch] == exp


def test_sample_data_multi_segment_parity_p000878_041s_and_v102s():
    """SegmentedRecordData physical/digital match across variable and fixed records."""
    rec_p = _read(_P000878, "physical", stop=7500)
    rec_d = _read(_P000878, "digital", stop=7500)
    seg_p = _segs(_P000878, "physical", stop=7500)
    seg_d = _segs(_P000878, "digital", stop=7500)
    kw = dict(unit_limits={"mV": (-5.0, 5.0), "NU": (0.0, 1.0)}, include_intervals=True)
    q_rp, q_rd = signal_quality(rec_p, **kw), signal_quality(rec_d, **kw)
    q_sp, q_sd = signal_quality(seg_p, **kw), signal_quality(seg_d, **kw)

    assert list(q_sp) == ["PLETH", "II", "V", "ABP"]
    for i, ch in enumerate(("PLETH", "II")):
        nan_frac = float(np.isnan(rec_p.signals.values[:, i]).mean())
        assert q_sp[ch].missing == pytest.approx(nan_frac)
    assert q_sp["V"].missing == 1.0 and q_sp["ABP"].missing == 1.0
    for ch in q_sp:
        _assert_quality_close(q_sd[ch], q_sp[ch])
        assert q_rd[ch].clipped is None and q_rd[ch].intervals["clipped"] == ()
        assert q_rd[ch].missing == pytest.approx(q_sp[ch].missing)
        assert q_rd[ch].units == q_sp[ch].units
    for ch in ("PLETH", "II"):
        assert q_rp[ch].clipped is None and q_rp[ch].intervals["clipped"] == ()
        _assert_quality_close(q_rp[ch], q_sp[ch], check_clipped=False)
    for ch in ("V", "ABP"):
        q = q_rp[ch]
        assert (q.missing, q.clipped, q.out_of_range, q.units) == (
            1.0,
            None,
            None,
            None,
        )

    fixed = [
        ("sample-data/multi-segment/041s/041s", dict(layout="expanded")),
        (_V102S, dict(stop=1000, layout="uniform")),
    ]
    for path, rkw in fixed:
        qs = [
            signal_quality(fn(path, kind=k, **rkw), include_intervals=True)
            for fn in (_read, _segs)
            for k in ("physical", "digital")
        ]
        ref = qs[0]
        if path.endswith("041s"):
            assert (ref["III"].n_samples, ref["III"].fs) == (8000, 500.0)
            assert (ref["ABP"].n_samples, ref["ABP"].fs) == (2000, 125.0)
        for other in qs[1:]:
            assert list(other) == list(ref)
            for ch in ref:
                _assert_quality_close(other[ch], ref[ch])


def test_sample_data_s25047_variable_layout_clipped_runs_and_select():
    """Verify s25047 per-segment clipped_samples=3 vs 1 and select() consistency."""
    rkw = dict(start=445000, stop=450000)
    rec_p, rec_d = _read(_S25047, "physical", **rkw), _read(_S25047, "digital", **rkw)
    rec_d2p = rec_d.to_physical()
    kw = dict(unit_limits={"mmHg": (20.0, 200.0)}, include_intervals=True)
    qp, qd, qd2p = (signal_quality(r, **kw) for r in (rec_p, rec_d, rec_d2p))
    qsp = signal_quality(_segs(_S25047, "physical", **rkw), **kw)
    qsd = signal_quality(_segs(_S25047, "digital", **rkw), **kw)

    assert qsp["ABP"].clipped == 0.0
    for ch in ("II", "V", "ABP"):
        assert qsp[ch].clipped is not None
        _assert_quality_close(qsd[ch], qsp[ch])
        for fq in (qp, qd, qd2p):
            assert fq[ch].clipped is None and fq[ch].intervals["clipped"] == ()
            assert fq[ch].missing == pytest.approx(qsp[ch].missing)
    for rec, ref_q in ((rec_p, qp), (rec_d, qd), (rec_d2p, qd2p)):
        q_sel = signal_quality(rec.select(channel_names=["II", "V"]), **kw)
        assert all(q_sel[ch] == ref_q[ch] for ch in ("II", "V"))
    assert qsp["ABP"].intervals["missing"][0] == _iv(0, 740, 125.0)

    # Segment 3234460_0001: clipping runs in II ([9, 5, 1]) & V (lo:[1], hi:[18, 17]).
    ckw, n_clip = dict(start=25740, stop=54377), 54377 - 25740
    c_sp, c_sd = _segs(_S25047, "physical", **ckw), _segs(_S25047, "digital", **ckw)
    qc_sp3 = signal_quality(c_sp, include_intervals=True)
    qc_sd3 = signal_quality(c_sd, include_intervals=True)
    qc_sp1 = signal_quality(c_sp, clipped_samples=1, include_intervals=True)
    qc_sd1 = signal_quality(c_sd, clipped_samples=1, include_intervals=True)

    assert qc_sp3["II"].clipped == pytest.approx(14 / n_clip)
    assert len(qc_sp3["II"].intervals["clipped"]) == 2
    assert qc_sp3["V"].clipped == pytest.approx(35 / n_clip)
    assert len(qc_sp3["V"].intervals["clipped"]) == 2
    assert qc_sp3["ABP"].clipped == 0.0 and qc_sp1["ABP"].clipped == 0.0
    assert qc_sp1["II"].clipped == pytest.approx(15 / n_clip)
    assert len(qc_sp1["II"].intervals["clipped"]) == 3
    assert qc_sp1["V"].clipped == pytest.approx(36 / n_clip)
    assert len(qc_sp1["V"].intervals["clipped"]) == 3
    for ch in ("II", "V", "ABP"):
        _assert_quality_close(qc_sd3[ch], qc_sp3[ch])
        _assert_quality_close(qc_sd1[ch], qc_sp1[ch])

    c_rd = _read(_S25047, "digital", **ckw)
    for flat_rec in (_read(_S25047, "physical", **ckw), c_rd, c_rd.to_physical()):
        qf = signal_quality(flat_rec, include_intervals=True)
        assert all(
            q.clipped is None and q.intervals["clipped"] == () for q in qf.values()
        )


def test_record_data_edits_do_not_use_stale_segment_headers():
    """with_values, with_calibration, with_channels, and select respect live state."""
    rec_p = _read(_P000878, "physical", stop=7500)
    rec_d = _read(_P000878, "digital", stop=7500)

    filled = np.linspace(0.0, 1.0, 7500)[:, None] * np.ones((1, 4))
    q_filled = signal_quality(rec_p.with_values(filled), flat_duration=None)
    assert all(q.missing == 0.0 and q.n_valid == 7500 for q in q_filled.values())

    ren = rec_p.with_channels(
        names=["P", "ECG_II", "ECG_V", "ART"], units=["V", "V", "V", "kPa"]
    )
    q_ren = signal_quality(ren, flat_duration=None, unit_limits={"V": (-10.0, 10.0)})
    assert list(q_ren) == ["P", "ECG_II", "ECG_V", "ART"]
    assert (q_ren["P"].units, q_ren["ART"].units) == ("V", "kPa")
    assert q_ren["P"].out_of_range is not None and q_ren["ART"].out_of_range is None

    orig_q = signal_quality(rec_d, flat_duration=None)
    reinterp = rec_d.with_calibration(
        adc_gain=[1.0] * 4, baseline=[0] * 4, mode="reinterpret"
    )
    q_re = _sq(reinterp, "PLETH", flat_duration=None, limits={"PLETH": (-10.0, 10.0)})
    assert q_re.mean != pytest.approx(orig_q["PLETH"].mean)
    assert q_re.out_of_range is not None
    q_re_p = _sq(reinterp.to_physical(), "PLETH", flat_duration=None)
    assert q_re_p.mean == pytest.approx(q_re.mean)

    rs_multi = rec_d.with_calibration(
        adc_gain=[50.0] * 4, baseline=[0] * 4, mode="rescale"
    )
    q_rsm = _sq(rs_multi, "PLETH", flat_duration=None)
    assert q_rsm.mean == pytest.approx(orig_q["PLETH"].mean, abs=0.02)

    r100_d = _read("sample-data/100", "digital", stop=500)
    q100 = _sq(r100_d, "MLII", flat_duration=None)
    r100_rs = r100_d.with_calibration(
        adc_gain=[400.0, 400.0], baseline=[0, 0], mode="rescale"
    )
    assert _sq(r100_rs, "MLII", flat_duration=None).mean == pytest.approx(
        q100.mean, abs=1e-2
    )

    sub = rec_p.select(start=3750, stop=7500, channel_names=["II"])
    q_sub = _sqi(sub, "II", flat_duration=None)
    sub_vals = sub.signals.values[:, 0]
    first_v = int(np.flatnonzero(np.isfinite(sub_vals))[0])
    assert q_sub.n_samples == 3750
    assert q_sub.missing == pytest.approx(float(np.isnan(sub_vals).mean()))
    assert q_sub.intervals["missing"][0] == _iv(0, first_v, q_sub.fs)


def test_cross_segment_flat_carryover_interval_merge_and_chan_stats():
    """Verify flat carry-over, interval merge, calibrated digital flat, and Chan."""
    seg = _seg(
        [
            (2, _rec1d([5.0, 5.0], units="mV")),
            (2, _rec1d([5.0, 8.0], units="mV")),
            (2, _rec1d([7.0, 7.0], units="mV")),
            (2, None),
            (2, _rec1d([7.0, 7.0], units="mV")),
        ]
    )
    q = _sqi(seg, flat_duration=0.3, limits={"S": (0.0, 6.0)})
    assert (q.n_samples, q.n_valid) == (10, 8)
    assert (q.missing, q.flat, q.out_of_range) == (
        pytest.approx(0.2),
        pytest.approx(0.3),
        pytest.approx(0.5),
    )
    assert q.intervals == {
        "missing": (_iv(6, 8),),
        "flat": (_iv(0, 3),),
        "clipped": (),
        "out_of_range": (_iv(3, 6), _iv(8, 10)),
    }

    # Adjacent distinct runs stay separate; 3 single-sample chunks fuse into [0, 3).
    seg_adj = _seg([(2, _rec1d([1.0, 1.0])), (2, _rec1d([2.0, 2.0]))])
    assert _sqi(seg_adj, flat_duration=0.2).intervals["flat"] == (_iv(0, 2), _iv(2, 4))
    q1 = _sqi(_seg([(1, _rec1d([4.0]))] * 3), flat_duration=0.3)
    assert q1.flat == 1.0 and q1.intervals["flat"] == (_iv(0, 3),)

    # Calibrated digital multi-segment: constant physical value stays flat across gains.
    d1 = _dig1d([100, 100], units="mV", fmt="16", adc_gain=100.0, baseline=0)
    d2 = _dig1d([200, 200], units="mV", fmt="16", adc_gain=200.0, baseline=0)
    q_cal = _sqi(_seg([(2, d1), (2, d2)], kind="digital"), flat_duration=0.4)
    assert (q_cal.flat, q_cal.mean, q_cal.std) == (1.0, 1.0, 0.0)
    assert q_cal.intervals["flat"] == (_iv(0, 4),)

    # Parallel Chan precision with 1e9 DC offset in 2 segments and constant 1e12+0.1.
    a = 1e9 + np.array([1.0, 2.0, 3.0, 4.0])
    b = 1e9 + np.array([5.0, 6.0, 7.0, 8.0, 9.0])
    comb = np.concatenate([a, b])
    qs = _sq(_seg([(len(a), _rec1d(a)), (len(b), _rec1d(b))]), flat_duration=None)
    assert qs.mean == pytest.approx(float(np.mean(comb)), rel=1e-12)
    assert qs.std == pytest.approx(float(np.std(comb, ddof=0)), rel=1e-10)

    cval = 1e12 + 0.1
    seg_c = _seg([(5, _rec1d(np.full(5, cval))), (7, _rec1d(np.full(7, cval)))])
    qc = _sq(seg_c, flat_duration=None)
    assert (qc.min, qc.max, qc.mean, qc.std) == (cval, cval, cval, 0.0)


def test_multi_segment_partial_indeterminacy_mixed_cal_and_var_dupes():
    """Cover partial clipping/OOR indeterminacy, mixed cal/uncal, and var duplicates."""
    s1 = _rec1d([12.7] * 4, units="mV", fmt="80", adc_gain=10.0, baseline=0)
    seg_part = _seg([(4, s1), (2, _rec1d([0.0, 100.0], units="uV"))])
    q_part = _sqi(seg_part, flat_duration=None, unit_limits={"mV": (-5.0, 5.0)})
    assert (q_part.clipped, q_part.out_of_range, q_part.units) == (None, None, None)
    assert q_part.intervals["clipped"] == () and q_part.intervals["out_of_range"] == ()
    ul = {"mV": (-20.0, 20.0), "uV": (-50.0, 50.0)}
    assert _sq(
        seg_part, flat_duration=None, unit_limits=ul
    ).out_of_range == pytest.approx(1 / 6)

    # Mixed calibrated + uncalibrated digital -> ADU; physical + uncalibrated -> raises.
    s_cal = _dig1d([300, 400], units="mV", fmt="16", adc_gain=100.0, baseline=0)
    s_uncal = _dig1d([100, 200], fmt="16")
    s_mix = _seg([(2, s_cal), (2, s_uncal)], kind="digital")
    q_adu = _sq(s_mix, flat_duration=None, limits={"S": (-5.0, 5.0)})
    assert (q_adu.units, q_adu.out_of_range, q_adu.min, q_adu.max, q_adu.clipped) == (
        None,
        None,
        100.0,
        400.0,
        0.0,
    )
    assert q_adu.mean == pytest.approx(250.0)
    mixed_pu = _seg([(2, _rec1d([1.0, 2.0])), (2, s_uncal)], kind=None)
    with pytest.raises(ValueError, match="uncalibrated"):
        signal_quality(mixed_pu, flat_duration=None)

    # Duplicate channel names in variable-layout SegmentedRecordData map by occurrence.
    both = _make_record_data(
        np.array([[1.0, 10.0], [1.0, 10.0]]),
        fs=10.0,
        names=["ECG", "ECG"],
        units=["mV", "mV"],
    )
    one = _rec1d([1.0, 3.0], name="ECG", units="mV")
    var_d = _seg(
        [(2, both), (2, one)],
        layout="variable",
        names=("ECG", "ECG"),
        channels=both.metadata.channels,
    )
    q_dup = signal_quality(var_d, flat_duration=0.3, include_intervals=True)
    assert list(q_dup) == ["ECG", "ECG_2"]
    assert q_dup["ECG"].missing == 0.0 and q_dup["ECG"].flat == pytest.approx(3 / 4)
    assert q_dup["ECG"].intervals["flat"] == (_iv(0, 3),)
    assert q_dup["ECG_2"].missing == pytest.approx(0.5)
    assert q_dup["ECG_2"].mean == pytest.approx(10.0)
    assert q_dup["ECG_2"].intervals["missing"] == (_iv(2, 4),)


def test_segmented_record_data_validation_and_zero_channels():
    """SegmentedRecordData validates ordering, non-overlap, bounds, and 0 channels."""
    seg, fixed_seg = _segs(_P000878, stop=7500), _segs(_V102S, stop=100)
    zf = dict(channel_names=(), samples_per_frame=(), channels=())
    assert signal_quality(replace(seg, metadata=replace(seg.metadata, **zf))) == {}

    fixed_zero = replace(fixed_seg, metadata=replace(fixed_seg.metadata, **zf))
    with pytest.raises(
        ValueError, match="Fixed-layout segment channel count must match master"
    ):
        signal_quality(fixed_zero)
    all_gap = tuple(replace(s, data=None) for s in fixed_seg.segments)
    assert signal_quality(replace(fixed_zero, segments=all_gap)) == {}

    s0, s1 = seg.segments[0], seg.segments[1]
    ov = SegmentData(s1.name, s0.master_stop - 10, s1.master_stop, None)
    shifted = SourceSelection(100, 7600, seg.source_selection.channels)
    bad_cases = (
        replace(seg, segments=tuple(reversed(seg.segments))),
        replace(seg, segments=(s0, ov)),
        replace(seg, segments=(SegmentData("~", 0, 8000, None),)),
        replace(seg, segments=(SegmentData("seg_0", 0, 2, "bad"),)),
        replace(seg, source_selection=shifted),
    )
    for bad in bad_cases:
        with pytest.raises(ValueError):
            signal_quality(bad)

    mid = replace(seg, segments=(seg.segments[1],))
    q_mid = _sqi(mid, "PLETH", flat_duration=None)
    vals = seg.segments[1].data.signals.values[:, 0]
    first_v = int(np.flatnonzero(np.isfinite(vals))[0])
    assert q_mid.n_samples == 7500 and q_mid.intervals["missing"][-1].stop == 7500
    assert q_mid.intervals["missing"][0] == _iv(0, 3750 + first_v, q_mid.fs)


def test_modern_digital_record_data_scalar_mask_and_nomask(tmp_path):
    """RecordData digital uses np.ma.getmaskarray safely for nomask and scalar True."""
    hdr = ["digi_mask 1 100 4", "digi_mask.dat 16 10/mV 16 0 0 0 0 ECG"]
    path = _write_rec(
        tmp_path, "digi_mask", hdr, np.array([10, 20, 30, 40], "<i2").tobytes()
    )
    rec = _read(path, "digital")
    assert rec.signals.values.mask is np.ma.nomask
    q_no = _sq(rec, "ECG", flat_duration=None)
    assert q_no.missing == 0.0 and q_no.mean == pytest.approx(2.5)

    all_m = np.ma.array(np.zeros((4, 1), np.int16), mask=True)
    q_all = _sqi(rec.with_values(all_m), "ECG", flat_duration=None)
    assert (q_all.missing, q_all.n_valid, q_all.clipped) == (1.0, 0, 0.0)
    assert q_all.intervals["missing"] == (_iv(0, 4, 100.0),)


def test_zero_channel_record_data():
    """Zero-channel RecordData returns an empty dict."""
    empty_rd = _segs(_P000878, stop=5750, channel_names=["II"]).segments[1].data
    assert isinstance(empty_rd, RecordData) and empty_rd.metadata.n_signals == 0
    assert signal_quality(empty_rd) == {}


def test_with_channels_units_on_mixed_unit_variable_multi_segment(tmp_path):
    """RecordData.with_channels(units=...) overrides mixed-unit variable segments."""
    h_mv = ["seg_mv 1 100 2", "seg_mv.dat 16 10/mV 16 0 0 0 0 ECG"]
    h_uv = ["seg_uv 1 100 2", "seg_uv.dat 16 10/uV 16 0 0 0 0 ECG"]
    _write_rec(tmp_path, "seg_mv", h_mv, np.array([10, 20], "<i2").tobytes())
    _write_rec(tmp_path, "seg_uv", h_uv, np.array([10, 200], "<i2").tobytes())
    (tmp_path / "mix_layout.hea").write_text(
        "mix_layout 1 100 0\n~ 0 10/mV 16 0 0 0 0 ECG\n", "ascii"
    )
    (tmp_path / "mix.hea").write_text(
        "mix/3 1 100 4\nmix_layout 0\nseg_mv 2\nseg_uv 2\n", "ascii"
    )
    rec = _read(tmp_path / "mix", "physical")
    ul = {"mV": (-5.0, 5.0)}
    q0 = _sq(rec, "ECG", flat_duration=None, unit_limits=ul)
    assert q0.units is None and q0.out_of_range is None
    q1 = _sq(rec.with_channels(units=["mV"]), "ECG", flat_duration=None, unit_limits=ul)
    assert q1.units == "mV" and q1.out_of_range == pytest.approx(0.25)


def test_uncalibrated_all_gap_multi_segment_parity(tmp_path):
    """Uncalibrated 100%-gap records handle clipped consistently across APIs."""
    hdr = ["u_seg 1 100 4", "u_seg.dat 16 0/mV 12 0 0 0 0 ECG"]
    _write_rec(tmp_path, "u_seg", hdr, np.array([10, 20, 30, 40], "<i2").tobytes())
    (tmp_path / "ufix.hea").write_text("ufix/2 1 100 8\n~ 4\nu_seg 4\n", "ascii")
    for kind, exp_u in (("physical", "mV"), ("digital", None)):
        qr = _sq(_read(tmp_path / "ufix", kind, stop=4), "ECG", flat_duration=None)
        qs = _sq(_segs(tmp_path / "ufix", kind, stop=4), "ECG", flat_duration=None)
        exp = SignalQuality(1.0, None, 0.0, None, *_NONE4, 4, 0, 100.0, exp_u)
        assert qr == qs == exp

    (tmp_path / "uvar_layout.hea").write_text(
        "uvar_layout 1 100 0\n~ 0 0/mV 12 0 0 0 0 ECG\n", "ascii"
    )
    (tmp_path / "uvar.hea").write_text(
        "uvar/2 1 100 10\nuvar_layout 0\n~ 10\n", "ascii"
    )
    q_svp = _sq(_segs(tmp_path / "uvar", "physical"), "ECG", flat_duration=None)
    q_rvp = _sq(_read(tmp_path / "uvar", "physical"), "ECG", flat_duration=None)
    assert (q_svp.clipped, q_svp.units) == (0.0, "mV")
    assert (q_rvp.missing, q_rvp.clipped, q_rvp.units) == (1.0, None, None)
