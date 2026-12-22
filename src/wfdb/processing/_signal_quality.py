"""Per-channel signal quality summaries for WFDB records."""

from __future__ import annotations

import datetime
import math
import numbers
import operator
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from wfdb.io._signal import INVALID_SAMPLE_VALUE, SAMPLE_VALUE_RANGE
from wfdb.io.headers import MultiSegmentHeader, SingleSegmentHeader
from wfdb.io.metadata import ChannelMetadata
from wfdb.io.record import MultiRecord, Record
from wfdb.io.segment_values import SegmentedRecordData
from wfdb.io.signal_values import ExpandedSignals, RecordData

__all__ = ["QualityInterval", "SignalQuality", "signal_quality"]

# Default WFDB gain used when decoding uncalibrated channels (gain 0/omitted).
_DEFAULT_ADC_GAIN = 200.0
_INTERVAL_KEYS = ("missing", "flat", "clipped", "out_of_range")
_LEGACY_META = (
    "sig_name",
    "units",
    "fmt",
    "adc_res",
    "adc_zero",
    "adc_gain",
    "baseline",
    "samps_per_frame",
)

_Bounds = tuple[float | None, float | None]
_Cal = tuple[float, float]
_LimitMap = Mapping[str, _Bounds]
_LegacyInfo = tuple[str, bool, int, int, tuple[int, ...], list[np.ndarray]]
_SegPayload = tuple[
    Sequence[str | None], Sequence[int], Sequence[np.ndarray], Sequence["_ChunkMeta"]
]


@dataclass(frozen=True, slots=True)
class QualityInterval:
    """A half-open sample interval ``[start, stop)`` with a quality issue.

    Indices and times are relative to the start of the channel's loaded view.

    Attributes
    ----------
    start, stop : int
        Inclusive start and exclusive end sample indices.
    start_time, stop_time : float
        Start and end times in seconds (``index / fs``).
    """

    start: int
    stop: int
    start_time: float
    stop_time: float


@dataclass(frozen=True)
class SignalQuality:
    """Per-channel signal quality metrics and valid-sample statistics.

    Fractions are over ``n_samples`` (the channel's loaded view). Missing
    samples never count toward ``flat``, ``clipped``, ``out_of_range``, or
    summary statistics; valid samples may overlap across quality issues.

    Attributes
    ----------
    missing : float or None
        Fraction of missing samples, or ``None`` if ``n_samples == 0``.
    flat : float or None
        Fraction of valid samples in constant runs meeting ``flat_duration``,
        or ``None`` if disabled or ``n_samples == 0``.
    clipped : float or None
        Fraction of valid samples at or beyond determinable digital rail
        bounds, or ``None`` if indeterminable or ``n_samples == 0``.
    out_of_range : float or None
        Fraction of valid samples outside ``limits`` / ``unit_limits``, or
        ``None`` if no limit applies or ``n_samples == 0``.
    min, max, mean, std : float or None
        Minimum, maximum, mean, and population std (``ddof=0``) of valid
        samples, or ``None`` if ``n_valid == 0``.
    n_samples, n_valid : int
        Total and non-missing sample counts in the channel's loaded view.
    fs : float
        Effective sampling frequency of the channel in Hz.
    units : str or None
        Consistent physical unit label, or ``None`` if unknown, inconsistent,
        or uncalibrated digital (ADU).
    intervals : dict of str to tuple of QualityInterval, optional
        Present when ``include_intervals=True`` with keys ``"missing"``,
        ``"flat"``, ``"clipped"``, and ``"out_of_range"``; else ``None``.
    """

    missing: float | None
    flat: float | None
    clipped: float | None
    out_of_range: float | None
    min: float | None
    max: float | None
    mean: float | None
    std: float | None
    n_samples: int
    n_valid: int
    fs: float
    units: str | None
    intervals: dict[str, tuple[QualityInterval, ...]] | None = None


@dataclass(frozen=True, slots=True)
class _ChunkMeta:
    kind: str
    fmt: str | None
    bounds: tuple[int, int] | None
    cal: _Cal | None
    decode_cal: _Cal | None
    units: str | None
    modern_digital: bool = False

    @property
    def clipped_ok(self) -> bool:
        return self.bounds is not None and (
            self.kind == "digital" or self.decode_cal is not None
        )


@dataclass(frozen=True, slots=True)
class _ChunkSpec:
    n_samples: int
    values: np.ndarray | None
    meta: _ChunkMeta | None


@dataclass(frozen=True, slots=True)
class _QualityOptions:
    flat_sec: float | None
    limits: _LimitMap
    unit_limits: _LimitMap
    include_intervals: bool


def signal_quality(
    record: RecordData | SegmentedRecordData | Record | MultiRecord,
    *,
    flat_duration: float | datetime.timedelta | None = 2.0,
    limits: _LimitMap | None = None,
    unit_limits: _LimitMap | None = None,
    include_intervals: bool = False,
) -> dict[str, SignalQuality]:
    """Compute per-channel signal quality metrics for a WFDB record.

    Inspects loaded signal values for missing samples, constant (flat) runs,
    digital rail clipping, out-of-range physical values, and valid-sample
    summary statistics without modifying the input record.

    Parameters
    ----------
    record : RecordData, SegmentedRecordData, Record, or MultiRecord
        A loaded WFDB record object. Header-only ``Record`` or ``MultiRecord``
        objects without loaded signal data are rejected.
    flat_duration : float, datetime.timedelta, or None, optional
        Minimum duration of consecutive equal valid samples counted as flat,
        in seconds (or as a ``timedelta``). Must be positive and finite when
        provided. Pass ``None`` to disable flat detection. Default is ``2.0``.
    limits : mapping of str to tuple, optional
        Case-sensitive per-channel physical limits mapping channel keys (or
        raw channel names) to inclusive ``(low, high)`` pairs. Either endpoint
        may be ``None`` (not both). Takes precedence over ``unit_limits``.
    unit_limits : mapping of str to tuple, optional
        Case-sensitive per-unit physical limits mapping unit strings (such as
        ``"mV"`` or ``"mmHg"``) to inclusive ``(low, high)`` pairs when no
        entry in ``limits`` matches the channel.
    include_intervals : bool, optional
        If ``True``, populate ``SignalQuality.intervals`` with half-open
        :class:`QualityInterval` tuples for ``"missing"``, ``"flat"``,
        ``"clipped"``, and ``"out_of_range"``. Default is ``False``.

    Returns
    -------
    dict of str to SignalQuality
        Mapping from channel key (preserving record channel order, with
        disambiguation for empty or duplicate names) to :class:`SignalQuality`.

    Raises
    ------
    TypeError
        If ``record`` is not a supported WFDB record type, or if ``limits`` /
        ``unit_limits`` is not a mapping with string keys.
    ValueError
        If ``fs``, ``flat_duration``, ``limits``, ``unit_limits``, or the
        record's internal signal/segment layout is invalid.

    Notes
    -----
    - **Physical vs. digital units:** Calibrated digital records report
      statistics (``min``, ``max``, ``mean``, ``std``), ``flat``, and
      ``out_of_range`` in physical units using each segment's ``adc_gain`` and
      ``baseline``. Uncalibrated digital channels (or multi-segment channels
      mixing calibrated and uncalibrated digital segments) report statistics
      and ``flat`` in raw ADU with ``units=None`` and ``out_of_range=None``.
    - **Missing samples:** Counted from ``NaN``/``±inf`` (and masked entries)
      in physical arrays, masked entries in ``RecordData`` /
      ``SegmentedRecordData`` digital arrays, format missing-sample markers or
      ``fmt="0"`` (or mask for masked arrays) in legacy ``Record`` /
      ``MultiRecord`` digital arrays, ``~`` gaps, and absent channels in
      variable-layout segments.
    - **Flat runs:** Constant runs of equal valid samples meeting
      ``flat_duration`` require at least ``max(2, ceil(flat_duration * fs))``
      consecutive samples (rounding near-exact floating products like
      ``0.14 * 100`` to the integer). Runs continue seamlessly across adjacent
      segments without gaps and are broken by missing samples or gaps.
    - **Limit precedence, keys, and clipping bounds:** Limits resolve in order
      ``limits[resolved_key]`` > ``limits[raw_name]`` > ``unit_limits[unit]``
      (case-sensitive, inclusive). Empty/``None`` names become ``"ch_0"``,
      ``"ch_1"``, ...; duplicates get ``"_2"``, ``"_3"``, ... avoiding
      collisions. Clipping bounds intersect the format's valid range (excluding
      its missing marker) with
      ``[adc_zero - 2**(adc_res - 1), adc_zero + 2**(adc_res - 1) - 1]`` when
      ``adc_res`` is known.
    - **Flattened multi-segment records:** For flattened ``RecordData`` views,
      ``clipped`` and ``units`` rely solely on ``record.metadata``. For
      variable-layout flattened ``RecordData`` views (physical, digital, or
      after ``.to_physical()``), ``clipped`` is always ``None`` because
      segments may differ in format, resolution, or calibration, or may have
      undergone digital rescaling. Use :func:`wfdb.read_segments`
      (``SegmentedRecordData``) or ``MultiRecord`` for per-segment ``clipped``
      detection.
    """
    if not isinstance(record, (RecordData, SegmentedRecordData, Record, MultiRecord)):
        raise TypeError(f"Unsupported record type: {type(record).__name__}")
    raw_flat = (
        flat_duration.total_seconds()
        if isinstance(flat_duration, datetime.timedelta)
        else flat_duration
    )
    flat_sec = (
        None if raw_flat is None else _require_real(raw_flat, "flat_duration", True)
    )
    opts = _QualityOptions(
        flat_sec,
        _validate_limits(limits, "limits"),
        _validate_limits(unit_limits, "unit_limits"),
        bool(include_intervals),
    )
    if isinstance(record, RecordData):
        return _quality_record_data(record, opts)
    if isinstance(record, SegmentedRecordData):
        return _quality_segmented_record_data(record, opts)
    if isinstance(record, Record):
        return _quality_legacy_record(record, opts)
    return _quality_legacy_multirecord(record, opts)


def _is_seq(val: object) -> bool:
    return isinstance(val, Sequence) and not isinstance(val, (str, bytes, bytearray))


def _require_real(val: object, name: str, positive: bool = False) -> float:
    if isinstance(val, (bool, np.bool_)) or not isinstance(val, numbers.Real):
        raise ValueError(f"{name} must be a real number, got {val!r}")
    try:
        res = float(val)
    except OverflowError as exc:
        raise ValueError(f"{name} must be finite, got {val!r}") from exc
    if not math.isfinite(res) or (positive and res <= 0.0):
        raise ValueError(f"{name} is invalid: {val!r}")
    return res


def _require_int(val: object, name: str, min_val: int = 0) -> int:
    if isinstance(val, (bool, np.bool_)):
        raise ValueError(f"{name} must be an integer, got {val!r}")
    try:
        res = int(operator.index(val))
    except TypeError as exc:
        raise ValueError(f"{name} must be an integer, got {val!r}") from exc
    if res < min_val:
        raise ValueError(f"{name} must be >= {min_val}, got {val!r}")
    return res


def _valid_int(val: object) -> int | None:
    ok = not isinstance(val, (bool, np.bool_)) and isinstance(val, (int, np.integer))
    return int(val) if ok else None


def _validate_spfs(raw: object, n_sig: int) -> tuple[int, ...]:
    if raw is None:
        return (1,) * n_sig
    if not _is_seq(raw) or len(raw) != n_sig:
        raise ValueError("samples_per_frame length does not match channel count")
    return tuple(
        1 if x is None else _require_int(x, f"spf[{i}]", 1) for i, x in enumerate(raw)
    )


def _validate_limits(mapping: _LimitMap | None, name: str) -> dict[str, _Bounds]:
    if mapping is None:
        return {}
    if not isinstance(mapping, Mapping):
        raise TypeError(f"{name} must be a mapping or None, got {type(mapping)}")
    out: dict[str, _Bounds] = {}
    for key, bounds in mapping.items():
        if not isinstance(key, str):
            raise TypeError(f"{name} keys must be strings, got {type(key).__name__}")
        if not key or not _is_seq(bounds) or len(bounds) != 2:
            raise ValueError(f"{name}[{key!r}] must have non-empty key and 2 bounds")
        lo = None if bounds[0] is None else _require_real(bounds[0], f"{name}[{key!r}]")
        hi = None if bounds[1] is None else _require_real(bounds[1], f"{name}[{key!r}]")
        if (lo is None and hi is None) or (
            lo is not None and hi is not None and lo > hi
        ):
            raise ValueError(f"{name}[{key!r}] has invalid bounds {bounds!r}")
        out[key] = (lo, hi)
    return out


def _resolve_channel_keys(raw_names: Sequence[str | None]) -> list[str]:
    bases = [
        n if isinstance(n, str) and n else f"ch_{i}" for i, n in enumerate(raw_names)
    ]
    rem, used, keys = Counter(bases), set(), []
    for base in bases:
        rem[base] -= 1
        if rem[base] == 0:
            del rem[base]
        key = base
        if key in used:
            n = 2
            while (key := f"{base}_{n}") in used or key in rem:
                n += 1
        used.add(key)
        keys.append(key)
    return keys


def _valid_cal(gain: object, baseline: object) -> _Cal | None:
    for v in (gain, baseline):
        if isinstance(v, (bool, np.bool_)) or not isinstance(v, numbers.Real):
            return None
    try:
        g, b = float(gain), float(baseline)
    except OverflowError:
        return None
    return (g, b) if (math.isfinite(g) and g > 0.0 and math.isfinite(b)) else None


def _digital_bounds(
    fmt: object, adc_res: object, adc_zero: object
) -> tuple[int, int] | None:
    fmt_b = adc_b = None
    if isinstance(fmt, str) and fmt in SAMPLE_VALUE_RANGE:
        lo, hi = SAMPLE_VALUE_RANGE[fmt]
        fmt_b = (lo + 1 if INVALID_SAMPLE_VALUE.get(fmt) == lo else lo, hi)
    if (res := _valid_int(adc_res)) is not None and res > 0:
        zero = 0 if adc_zero is None else _valid_int(adc_zero)
        if zero is not None:
            half = 1 << (res - 1)
            adc_b = (zero - half, zero + half - 1)
    if fmt_b is None or adc_b is None:
        return fmt_b or adc_b
    lo, hi = max(fmt_b[0], adc_b[0]), min(fmt_b[1], adc_b[1])
    return None if lo > hi else (lo, hi)


def _extract_missing(
    arr: np.ndarray, meta: _ChunkMeta
) -> tuple[np.ndarray, np.ndarray]:
    data = np.asarray(np.ma.getdata(arr))
    if meta.kind == "physical":
        miss = ~np.isfinite(data)
        if isinstance(arr, np.ma.MaskedArray):
            miss |= np.asarray(np.ma.getmaskarray(arr), dtype=bool)
        return data, miss
    if meta.modern_digital or isinstance(arr, np.ma.MaskedArray):
        return data, np.asarray(np.ma.getmaskarray(arr), dtype=bool)
    if meta.fmt == "0":
        return data, np.ones(data.shape, dtype=bool)
    marker = INVALID_SAMPLE_VALUE.get(meta.fmt) if meta.fmt else None
    if marker is not None:
        info = np.iinfo(data.dtype)
        if info.min <= marker <= info.max:
            return data, data == data.dtype.type(marker)
    return data, np.zeros(data.shape, dtype=bool)


def _int_to_bound_float(value: int) -> float:
    return float(value) if value.bit_length() < 1024 else math.copysign(math.inf, value)


def _clipped_mask(
    data: np.ndarray, valid: np.ndarray, meta: _ChunkMeta
) -> np.ndarray | None:
    if not meta.clipped_ok:
        return None
    low, high = meta.bounds
    out = np.zeros(len(data), dtype=bool)
    if not np.any(valid):
        return out
    if meta.kind == "physical":
        gain, base = meta.decode_cal
        pv = data[valid].astype(np.float64, copy=False)
        lo_f, hi_f = _int_to_bound_float(low), _int_to_bound_float(high)
        with np.errstate(over="ignore", invalid="ignore"):
            d_est = np.rint(pv * gain + base)
            out[valid] = (d_est <= lo_f) | (d_est >= hi_f)
        return out
    sub, info = data[valid], np.iinfo(data.dtype)
    if low >= info.max or high <= info.min:
        out[valid] = True
    else:
        lo_m = False if low < info.min else sub <= sub.dtype.type(low)
        hi_m = False if high > info.max else sub >= sub.dtype.type(high)
        out[valid] = lo_m | hi_m
    return out


def _mask_edges(mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    padded = np.empty(len(mask) + 2, dtype=bool)
    padded[0] = padded[-1] = False
    padded[1:-1] = mask
    edges = np.flatnonzero(padded[1:] != padded[:-1])
    return edges[0::2], edges[1::2]


def _append_iv(target: list[QualityInterval], a: int, b: int, fs: float) -> None:
    if a < b:
        if target and target[-1].stop == a:
            p = target[-1]
            target[-1] = QualityInterval(p.start, b, p.start_time, b / fs)
        else:
            target.append(QualityInterval(a, b, a / fs, b / fs))


class _ChannelAccumulator:
    """Stream per-chunk quality metrics and scaled Chan/Welford stats."""

    def __init__(
        self,
        key: str,
        raw: str | None,
        fs: float,
        opts: _QualityOptions,
        fb: _ChunkMeta | None,
        adu: bool,
    ) -> None:
        self.key, self.raw, self.fs = key, raw, fs
        self.opts, self.fb, self.adu = opts, fb, adu
        self.flat_on = opts.flat_sec is not None
        self.min_run: int | None = None
        if opts.flat_sec is not None and math.isfinite(ex := opts.flat_sec * fs):
            nr = round(ex)
            ok = math.isclose(ex, nr, rel_tol=1e-9, abs_tol=1e-12)
            self.min_run = max(2, int(nr if ok else math.ceil(ex)))
        self.n_samples = self.n_valid = 0
        self.counts = dict.fromkeys(_INTERVAL_KEYS, 0)
        self.v_ok = {"clipped": True, "out_of_range": True}
        self.p_ok = {"clipped": True, "out_of_range": True}
        self.saw_present = False
        self.seen_units: set[str | None] = set()
        self.s_min, self.s_max = math.inf, -math.inf
        self.s_mean = self.s_scale = self.s_m2 = 0.0
        self.tail: tuple[int, int, float | int] | None = None
        self.iv: dict[str, list[QualityInterval]] = {k: [] for k in _INTERVAL_KEYS}

    def add_missing(self, count: int) -> None:
        if count > 0:
            self._flush_tail()
            off = self.n_samples
            self.n_samples += count
            self.counts["missing"] += count
            if self.opts.include_intervals:
                _append_iv(self.iv["missing"], off, off + count, self.fs)

    def add_chunk(self, arr: np.ndarray, meta: _ChunkMeta) -> None:
        n, off = len(arr), self.n_samples
        self.saw_present = True
        self.seen_units.add(meta.units)
        self.p_ok["clipped"] &= meta.clipped_ok
        limit = self._limit(meta)
        self.p_ok["out_of_range"] &= limit is not None
        if n == 0:
            return
        data, missing = _extract_missing(arr, meta)
        valid = ~missing
        n_miss = self._rec("missing", missing, off)
        self.n_samples += n
        if n_miss == n:
            self._flush_tail()
            return
        sv, fv = self._prepare(data, valid, n_miss, meta)
        self._update_stats(sv)
        if self.flat_on:
            self._update_flat(valid, fv, off)
        if self.v_ok["clipped"]:
            self._set_opt("clipped", _clipped_mask(data, valid, meta), off)
        if self.v_ok["out_of_range"]:
            oor = None
            if limit is not None:
                lo, hi = limit
                oor = np.zeros(n, dtype=bool)
                lo_m = sv < lo if lo is not None else False
                hi_m = sv > hi if hi is not None else False
                oor[valid] = lo_m | hi_m
            self._set_opt("out_of_range", oor, off)

    def _rec(self, metric: str, mask: np.ndarray, off: int) -> int:
        cnt = int(np.count_nonzero(mask))
        self.counts[metric] += cnt
        if self.opts.include_intervals and cnt:
            starts, stops = _mask_edges(mask)
            for s, e in zip(starts.tolist(), stops.tolist()):
                _append_iv(self.iv[metric], off + s, off + e, self.fs)
        return cnt

    def _set_opt(self, metric: str, mask: np.ndarray | None, off: int) -> None:
        if mask is None:
            self.v_ok[metric] = False
            self.counts[metric] = 0
            self.iv[metric].clear()
        else:
            self._rec(metric, mask, off)

    def _limit(self, meta: _ChunkMeta) -> _Bounds | None:
        if meta.kind == "digital" and (self.adu or meta.cal is None):
            return None
        lims = self.opts.limits
        if self.key in lims:
            return lims[self.key]
        if self.raw is not None and self.raw in lims:
            return lims[self.raw]
        return self.opts.unit_limits.get(meta.units) if meta.units else None

    def _prepare(
        self, data: np.ndarray, valid: np.ndarray, n_miss: int, meta: _ChunkMeta
    ) -> tuple[np.ndarray, np.ndarray]:
        if meta.kind == "physical" or self.adu or meta.cal is None:
            return data[valid].astype(np.float64, copy=False), data
        gain, base = meta.cal
        with np.errstate(over="ignore"):
            phys = (data[valid].astype(np.float64, copy=False) - base) / gain
        if not self.flat_on:
            return phys, data
        if n_miss == 0:
            return phys, phys
        fv = np.zeros(len(data), dtype=np.float64)
        fv[valid] = phys
        return phys, fv

    def _update_stats(self, vals: np.ndarray) -> None:
        n_b = len(vals)
        lo, hi = float(np.min(vals)), float(np.max(vals))
        if lo == hi:
            mean_b, sc_b, m2_b = lo, 0.0, 0.0
        elif (half := 0.5 * hi - 0.5 * lo) > 0.0:
            center = 0.5 * lo + 0.5 * hi
            with np.errstate(over="ignore"):
                norm = (vals - center) / half
            nm = float(np.mean(norm, dtype=np.float64))
            nd = norm - nm
            mean_b, sc_b = center + nm * half, half
            m2_b = float(np.sum(nd * nd, dtype=np.float64))
        else:
            mean_b = float(np.mean(vals, dtype=np.float64))
            diff = vals - mean_b
            sc_b, m2_b = 1.0, float(np.sum(diff * diff, dtype=np.float64))
        if self.n_valid == 0:
            self.n_valid, self.s_min, self.s_max = n_b, lo, hi
            self.s_mean, self.s_scale, self.s_m2 = mean_b, sc_b, m2_b
            return
        n_a, n_new = self.n_valid, self.n_valid + n_b
        w_a, w_b, prev = n_a / n_new, n_b / n_new, self.s_mean
        delta = mean_b - prev
        if math.isfinite(delta):
            self.s_mean = prev + delta * w_b
            ns = max(self.s_scale, sc_b, abs(delta))
            dsc = (delta / ns) if ns > 0.0 else 0.0
        else:
            self.s_mean = prev * w_a + mean_b * w_b
            dh = 0.5 * mean_b - 0.5 * prev
            ns = max(self.s_scale, sc_b, abs(dh))
            dsc = (2.0 * (dh / ns)) if ns > 0.0 else 0.0
        if ns > 0.0:
            ra, rb = self.s_scale / ns, sc_b / ns
            self.s_m2 = self.s_m2 * ra * ra + m2_b * rb * rb + dsc * dsc * (n_a * w_b)
            self.s_scale = ns
        self.n_valid = n_new
        self.s_min, self.s_max = min(self.s_min, lo), max(self.s_max, hi)

    def _emit_flat(self, a: int, b: int) -> None:
        if self.min_run is not None and b - a >= self.min_run:
            self.counts["flat"] += b - a
            if self.opts.include_intervals:
                fs = self.fs
                self.iv["flat"].append(QualityInterval(a, b, a / fs, b / fs))

    def _flush_tail(self) -> None:
        if self.tail is not None:
            self._emit_flat(self.tail[0], self.tail[1])
            self.tail = None

    def _update_flat(self, valid: np.ndarray, vals: np.ndarray, off: int) -> None:
        if self.min_run is None:
            return
        n, tail = len(valid), self.tail
        cont = (
            tail is not None
            and tail[1] == off
            and bool(valid[0])
            and bool(vals[0].item() == tail[2])
        )
        if not cont:
            self._flush_tail()
        same = valid[1:] & valid[:-1] & (vals[1:] == vals[:-1]) if n >= 2 else None
        if same is not None and np.any(same):
            starts, rs = _mask_edges(same)
            stops = rs + 1
        else:
            starts = stops = np.empty(0, dtype=np.intp)
        lo_i = 0
        if cont:
            at0 = len(starts) > 0 and int(starts[0]) == 0
            p_end = int(stops[0]) if at0 else 1
            if p_end == n:
                self.tail = (tail[0], off + n, tail[2])
                return
            self._emit_flat(tail[0], off + p_end)
            self.tail, lo_i = None, (1 if at0 else 0)
        hi_i = len(starts)
        if hi_i > lo_i and int(stops[-1]) == n:
            self.tail = (off + int(starts[-1]), off + n, vals[-1].item())
            hi_i -= 1
        elif bool(valid[-1]):
            self.tail = (off + n - 1, off + n, vals[-1].item())
        if lo_i < hi_i:
            ms, me = starts[lo_i:hi_i], stops[lo_i:hi_i]
            keep = (me - ms) >= self.min_run
            if np.any(keep):
                self.counts["flat"] += int(np.sum((me - ms)[keep]))
                if self.opts.include_intervals:
                    fs = self.fs
                    for s, e in zip(ms[keep].tolist(), me[keep].tolist()):
                        a, b = off + s, off + e
                        self.iv["flat"].append(QualityInterval(a, b, a / fs, b / fs))

    def _final_units_and_ok(self) -> tuple[str | None, bool, bool]:
        fb = self.fb
        if self.adu:
            units = None
        elif self.saw_present:
            units = next(iter(self.seen_units)) if len(self.seen_units) == 1 else None
        elif fb is None or (fb.kind == "digital" and fb.cal is None):
            units = None
        else:
            units = fb.units
        if self.n_valid > 0:
            return units, self.v_ok["clipped"], self.v_ok["out_of_range"]
        if self.saw_present:
            return units, self.p_ok["clipped"], self.p_ok["out_of_range"]
        if fb is not None:
            return units, fb.clipped_ok, self._limit(fb) is not None
        return units, False, False

    def finalize(self) -> SignalQuality:
        self._flush_tail()
        units, c_ok, o_ok = self._final_units_and_ok()
        if self.n_samples == 0:
            fracs: dict[str, float | None] = dict.fromkeys(_INTERVAL_KEYS, None)
        else:
            d = float(self.n_samples)
            fracs = {
                "missing": self.counts["missing"] / d,
                "flat": (self.counts["flat"] / d) if self.flat_on else None,
                "clipped": (self.counts["clipped"] / d) if c_ok else None,
                "out_of_range": (self.counts["out_of_range"] / d) if o_ok else None,
            }
        min_v = max_v = mean_v = std_v = None
        if self.n_valid > 0:
            if self.s_min == self.s_max:
                min_v = max_v = mean_v = self.s_min
                std_v = 0.0
            else:
                min_v, max_v, mean_v = self.s_min, self.s_max, self.s_mean
                max_std = 0.5 * self.s_max - 0.5 * self.s_min
                std_v = min(
                    math.sqrt(max(0.0, self.s_m2 / self.n_valid)) * self.s_scale,
                    max_std,
                )
        iv = None
        if self.opts.include_intervals:
            iv = {
                k: tuple(self.iv[k]) if fracs[k] is not None else ()
                for k in _INTERVAL_KEYS
            }
        return SignalQuality(
            missing=fracs["missing"],
            flat=fracs["flat"],
            clipped=fracs["clipped"],
            out_of_range=fracs["out_of_range"],
            min=min_v,
            max=max_v,
            mean=mean_v,
            std=std_v,
            n_samples=self.n_samples,
            n_valid=self.n_valid,
            fs=self.fs,
            units=units,
            intervals=iv,
        )


def _evaluate_channels(
    names: Sequence[str | None],
    fs: float,
    spfs: tuple[int, ...],
    channel_chunks: Sequence[Sequence[_ChunkSpec]],
    fbs: Sequence[_ChunkMeta | None],
    opts: _QualityOptions,
) -> dict[str, SignalQuality]:
    out: dict[str, SignalQuality] = {}
    for i, key in enumerate(_resolve_channel_keys(names)):
        chunks, fb = channel_chunks[i], fbs[i]
        present = [c.meta for c in chunks if c.meta is not None]
        has_phys = any(m.kind == "physical" for m in present)
        has_uncal_d = any(
            m.kind == "digital" and m.cal is None and m.fmt != "0" for m in present
        )
        if has_phys and has_uncal_d:
            raise ValueError(f"Channel {key!r} mixes physical and uncalibrated digital")
        fb_uncal = fb is not None and fb.kind == "digital" and fb.cal is None
        adu = has_uncal_d or (not present and fb_uncal)
        acc = _ChannelAccumulator(key, names[i], float(fs * spfs[i]), opts, fb, adu)
        for chunk in chunks:
            if chunk.values is None or chunk.meta is None:
                acc.add_missing(chunk.n_samples)
            else:
                acc.add_chunk(chunk.values, chunk.meta)
        out[key] = acc.finalize()
    return out


def _collect_segment_chunks(
    entries: Sequence[tuple[int, _SegPayload | None]],
    is_var: bool,
    names: Sequence[str | None],
    spfs: tuple[int, ...],
) -> list[list[_ChunkSpec]]:
    n_sig = len(spfs)
    chunks: list[list[_ChunkSpec]] = [[] for _ in range(n_sig)]
    for frames, payload in entries:
        if payload is None:
            if frames > 0:
                for i, spf in enumerate(spfs):
                    chunks[i].append(_ChunkSpec(frames * spf, None, None))
            continue
        s_names, s_spfs, s_arrs, s_metas = payload
        if not is_var and len(s_arrs) != n_sig:
            raise ValueError("Fixed-layout segment channel count must match master")
        if frames <= 0:
            continue
        by_name: dict[str | None, list[int]] = {}
        if is_var:
            for idx, name in enumerate(s_names):
                by_name.setdefault(name, []).append(idx)
        seen: Counter[str | None] = Counter()
        for ci in range(n_sig):
            if is_var:
                name = names[ci]
                matches, occ = by_name.get(name, ()), seen[name]
                seen[name] += 1
                loc = matches[occ] if occ < len(matches) else None
            else:
                loc = ci
            if loc is None:
                chunks[ci].append(_ChunkSpec(frames * spfs[ci], None, None))
                continue
            if s_spfs[loc] != spfs[ci]:
                raise ValueError("Segment samples_per_frame does not match master")
            arr = s_arrs[loc]
            chunks[ci].append(_ChunkSpec(len(arr), arr, s_metas[loc]))
    return chunks


def _meta_from_channel(
    ch: ChannelMetadata, kind: str, allow_uncal: bool, allow_bounds: bool = True
) -> _ChunkMeta:
    log, sto = ch.logical, ch.storage
    cal = _valid_cal(log.adc_gain, log.baseline)
    dec = cal
    if dec is None and allow_uncal and kind == "physical":
        if log.adc_gain is None and log.baseline is not None:
            dec = _valid_cal(_DEFAULT_ADC_GAIN, log.baseline)
    bounds = (
        _digital_bounds(sto.format, sto.adc_res, sto.adc_zero) if allow_bounds else None
    )
    units = log.units if isinstance(log.units, str) and log.units else None
    return _ChunkMeta(kind, sto.format, bounds, cal, dec, units, kind == "digital")


def _meta_from_record_data(rec: RecordData, ch_idx: int) -> _ChunkMeta:
    hdr, kind = rec.source_header, rec.signals.kind
    is_multi = isinstance(hdr, MultiSegmentHeader)
    allow_uncal = not rec.source_segments and isinstance(hdr, SingleSegmentHeader)
    if not allow_uncal and is_multi and hdr.layout == "fixed":
        sh, sel = rec.source_signal_header, rec.source_selection
        if isinstance(sh, SingleSegmentHeader) and sel:
            if len(sel.channels) == rec.metadata.n_signals:
                si = sel.channels[ch_idx]
                allow_uncal = (
                    0 <= si < len(sh.signals) and sh.signals[si].adc_gain is None
                )
    allow_b = not (is_multi and hdr.layout == "variable")
    return _meta_from_channel(rec.metadata.channels[ch_idx], kind, allow_uncal, allow_b)


def _record_data_payload(sd: RecordData) -> _SegPayload:
    n_s, exp = sd.metadata.n_signals, isinstance(sd.signals, ExpandedSignals)
    vals = sd.signals.values
    arrs = vals if exp else [vals[:, i] for i in range(n_s)]
    spfs = sd.signals.samples_per_frame if exp else (1,) * n_s
    names = [s.name for s in sd.metadata.signals]
    metas = [_meta_from_record_data(sd, i) for i in range(n_s)]
    return names, spfs, arrs, metas


def _quality_record_data(
    rec: RecordData, opts: _QualityOptions
) -> dict[str, SignalQuality]:
    fs = _require_real(rec.metadata.fs, "fs", True)
    if rec.metadata.n_signals == 0:
        return {}
    names, spfs, arrs, metas = _record_data_payload(rec)
    chunks = [[_ChunkSpec(len(arrs[i]), arrs[i], metas[i])] for i in range(len(arrs))]
    return _evaluate_channels(names, fs, tuple(spfs), chunks, metas, opts)


def _validate_segment_data(
    rec: SegmentedRecordData, idx: int, sd: object, n_frames: int, fs: float
) -> RecordData:
    if not isinstance(sd, RecordData) or sd.metadata.n_frames != n_frames:
        raise ValueError(f"segments[{idx}].data is invalid or frame mismatch")
    if _require_real(sd.metadata.fs, "fs", True) != fs:
        raise ValueError(f"segments[{idx}].data fs mismatch")
    if rec.metadata.kind and sd.signals.kind != rec.metadata.kind:
        raise ValueError(f"segments[{idx}].data kind mismatch")
    if rec.metadata.signal_layout is not None:
        is_exp = isinstance(sd.signals, ExpandedSignals)
        if is_exp != (rec.metadata.signal_layout == "expanded"):
            raise ValueError(f"segments[{idx}].data layout mismatch")
    return sd


def _quality_segmented_record_data(
    rec: SegmentedRecordData, opts: _QualityOptions
) -> dict[str, SignalQuality]:
    fs = _require_real(rec.metadata.fs, "fs", True)
    sel = rec.source_selection
    s0 = _require_int(sel.start, "source_selection.start")
    s1 = _require_int(sel.stop, "source_selection.stop")
    if s1 < s0 or rec.metadata.n_frames != s1 - s0:
        raise ValueError("SegmentedRecordData n_frames/source_selection mismatch")
    spfs = _validate_spfs(rec.metadata.samples_per_frame, rec.metadata.n_signals)
    entries: list[tuple[int, _SegPayload | None]] = []
    prev = s0
    for idx, seg in enumerate(rec.segments):
        a = _require_int(seg.master_start, f"segments[{idx}].master_start")
        b = _require_int(seg.master_stop, f"segments[{idx}].master_stop")
        if a > b or a < s0 or b > s1 or a < prev:
            raise ValueError(f"segments[{idx}] range [{a}, {b}) is invalid")
        if a > prev:
            entries.append((a - prev, None))
        payload = None
        if seg.data is not None:
            sd = _validate_segment_data(rec, idx, seg.data, b - a, fs)
            payload = _record_data_payload(sd)
        entries.append((b - a, payload))
        prev = b
    if s1 > prev:
        entries.append((s1 - prev, None))
    n_sig = rec.metadata.n_signals
    names = rec.metadata.channel_names
    chunks = _collect_segment_chunks(entries, rec.layout != "fixed", names, spfs)
    if n_sig == 0:
        return {}
    kind, chans = rec.metadata.kind or "physical", rec.metadata.channels
    fbs = [
        _meta_from_channel(chans[i], kind, True) if i < len(chans) else None
        for i in range(n_sig)
    ]
    return _evaluate_channels(names, fs, spfs, chunks, fbs, opts)


def _check_legacy_meta(rec: Record, n_sig: int) -> None:
    for field in _LEGACY_META:
        val = getattr(rec, field, None)
        if val is not None and (not _is_seq(val) or len(val) != n_sig):
            raise ValueError(f"Record.{field} must be a sequence of length {n_sig}")


def _check_array(arr: object, ndim: int, kinds: str, label: str) -> np.ndarray:
    if (
        not isinstance(arr, np.ndarray)
        or arr.ndim != ndim
        or arr.dtype.kind not in kinds
    ):
        raise ValueError(f"{label} must be a {ndim}D numeric array")
    return arr


def _extract_legacy_arrays(rec: Record) -> _LegacyInfo:
    for attr, kind, exp in (
        ("e_p_signal", "physical", True),
        ("e_d_signal", "digital", True),
        ("p_signal", "physical", False),
        ("d_signal", "digital", False),
    ):
        if (raw := getattr(rec, attr)) is not None:
            break
    else:
        raise ValueError("Record has no loaded signal arrays")
    kinds = "fiu" if kind == "physical" else "iu"
    if not exp:
        a2 = _check_array(raw, 2, kinds, f"Record {kind} uniform signal")
        n_frames, n_sig = int(a2.shape[0]), int(a2.shape[1])
        spfs, arrays = (1,) * n_sig, [a2[:, i] for i in range(n_sig)]
    else:
        if not isinstance(raw, (list, tuple)):
            raise ValueError(f"Record {kind} expanded signal must be a list/tuple")
        n_sig = len(raw)
        arrays = [_check_array(a, 1, kinds, f"Ch {i}") for i, a in enumerate(raw)]
        spfs = _validate_spfs(rec.samps_per_frame, n_sig)
        if n_sig == 0:
            n_frames = (
                0 if rec.sig_len is None else _require_int(rec.sig_len, "sig_len")
            )
        else:
            counts = set()
            for idx, (a, spf) in enumerate(zip(arrays, spfs)):
                if len(a) % spf != 0:
                    raise ValueError(f"Expanded channel {idx} not divisible by {spf}")
                counts.add(len(a) // spf)
            if len(counts) != 1:
                raise ValueError("Expanded channels must span the same frame count")
            n_frames = next(iter(counts))
    if rec.n_sig is not None and _require_int(rec.n_sig, "n_sig") != n_sig:
        raise ValueError("Record.n_sig does not match signal array")
    if rec.sig_len is not None and _require_int(rec.sig_len, "sig_len") != n_frames:
        raise ValueError("Record.sig_len does not match frame count")
    _check_legacy_meta(rec, n_sig)
    return kind, exp, n_frames, n_sig, spfs, arrays


def _meta_from_legacy(rec: Record, i: int, kind: str) -> _ChunkMeta:
    fmt = rec.fmt[i] if rec.fmt is not None else None
    res = rec.adc_res[i] if rec.adc_res is not None else None
    zero = rec.adc_zero[i] if rec.adc_zero is not None else None
    cal = _valid_cal(
        rec.adc_gain[i] if rec.adc_gain is not None else None,
        rec.baseline[i] if rec.baseline is not None else None,
    )
    raw_u = rec.units[i] if rec.units is not None else None
    units = raw_u if isinstance(raw_u, str) and raw_u else None
    fmt_s = fmt if isinstance(fmt, str) else None
    return _ChunkMeta(kind, fmt_s, _digital_bounds(fmt, res, zero), cal, cal, units)


def _quality_legacy_record(
    rec: Record, opts: _QualityOptions
) -> dict[str, SignalQuality]:
    fs = _require_real(rec.fs, "fs", True)
    kind, _, _, n_sig, spfs, arrays = _extract_legacy_arrays(rec)
    if n_sig == 0:
        return {}
    names = list(rec.sig_name) if rec.sig_name is not None else [None] * n_sig
    metas = [_meta_from_legacy(rec, i, kind) for i in range(n_sig)]
    chunks = [[_ChunkSpec(len(arrays[i]), arrays[i], metas[i])] for i in range(n_sig)]
    return _evaluate_channels(names, fs, spfs, chunks, metas, opts)


def _resolve_multirecord_lengths(rec: MultiRecord) -> list[int]:
    segs = rec.segments
    if segs is None or not _is_seq(segs):
        raise ValueError("MultiRecord must have loaded segments")
    if rec.layout not in (None, "fixed", "variable"):
        raise ValueError(f"Invalid MultiRecord.layout: {rec.layout!r}")
    if rec.seg_len is None:
        lengths: list[int] = []
        for idx, seg in enumerate(segs):
            if not isinstance(seg, Record):
                raise ValueError(f"segments[{idx}] requires Record or explicit seg_len")
            if seg.sig_len is not None:
                lengths.append(_require_int(seg.sig_len, f"seg_len[{idx}]"))
            elif idx == 0 and rec.layout == "variable":
                lengths.append(0)
            else:
                lengths.append(_extract_legacy_arrays(seg)[2])
    else:
        if not _is_seq(rec.seg_len) or len(rec.seg_len) != len(segs):
            raise ValueError("MultiRecord.seg_len must match segments length")
        lengths = [_require_int(x, f"seg_len[{i}]") for i, x in enumerate(rec.seg_len)]
    if rec.sig_len is not None and _require_int(rec.sig_len, "sig_len") != sum(lengths):
        raise ValueError("MultiRecord.sig_len does not match sum(seg_len)")
    return lengths


def _names_from_obj(obj: Record | MultiRecord) -> tuple[int, list[str | None]] | None:
    if obj.sig_name is not None:
        if not _is_seq(obj.sig_name):
            raise ValueError("sig_name must be a sequence")
        names = list(obj.sig_name)
        if obj.n_sig is not None and obj.n_sig != len(names):
            raise ValueError("n_sig does not match sig_name length")
        return len(names), names
    if obj.n_sig is not None:
        n = _require_int(obj.n_sig, "n_sig")
        return n, [None] * n
    return None


def _load_multirecord_entries(
    pairs: Sequence[tuple[Record | None, int]], fs: float
) -> tuple[list[tuple[int, _SegPayload | None]], dict[int, _LegacyInfo]]:
    entries: list[tuple[int, _SegPayload | None]] = []
    loaded: dict[int, _LegacyInfo] = {}
    modes: set[bool] = set()
    for idx, (seg, exp_len) in enumerate(pairs):
        if seg is None:
            entries.append((exp_len, None))
            continue
        if not isinstance(seg, Record):
            raise ValueError(f"MultiRecord segment {idx} must be a Record or None")
        if seg.fs is not None and _require_real(seg.fs, "fs", True) != fs:
            raise ValueError(f"Segment {idx} fs does not match MultiRecord ({fs})")
        info = _extract_legacy_arrays(seg)
        if info[2] != exp_len:
            raise ValueError(f"Segment {idx} frames ({info[2]}) != seg_len ({exp_len})")
        loaded[idx] = info
        modes.add(info[1])
        kind, _, _, seg_n, s_spfs, s_arrs = info
        s_names = list(seg.sig_name) if seg.sig_name is not None else [None] * seg_n
        s_metas = [_meta_from_legacy(seg, i, kind) for i in range(seg_n)]
        entries.append((exp_len, (s_names, s_spfs, s_arrs, s_metas)))
    if len(modes) > 1:
        raise ValueError("MultiRecord cannot mix uniform and expanded data segments")
    return entries, loaded


def _multirecord_master(
    rec: MultiRecord,
    is_var: bool,
    pairs: Sequence[tuple[Record | None, int]],
    loaded: Mapping[int, _LegacyInfo],
) -> tuple[int, list[str | None], tuple[int, ...], Record | None]:
    if is_var:
        layout_rec = rec.segments[0]
        if not isinstance(layout_rec, Record):
            raise ValueError("Variable-layout MultiRecord requires layout segments[0]")
        pair = _names_from_obj(layout_rec) or _names_from_obj(rec)
        if pair is None:
            raise ValueError("Variable-layout MultiRecord lacks master channel info")
        n_sig, names = pair
        _check_legacy_meta(layout_rec, n_sig)
        use_spf = any(info[1] for info in loaded.values()) or not loaded
        spfs = (
            _validate_spfs(layout_rec.samps_per_frame, n_sig)
            if use_spf
            else (1,) * n_sig
        )
        return n_sig, names, spfs, layout_rec
    first = next((i for i, (s, _) in enumerate(pairs) if s is not None), None)
    if first is not None:
        seg = pairs[first][0]
        _, _, _, n_sig, spfs, _ = loaded[first]
        if rec.n_sig is not None and _require_int(rec.n_sig, "n_sig") != n_sig:
            raise ValueError("MultiRecord.n_sig does not match segment channel count")
        names = list(seg.sig_name) if seg.sig_name is not None else [None] * n_sig
        return n_sig, names, spfs, seg
    pair = _names_from_obj(rec)
    if pair is None:
        raise ValueError("MultiRecord with only None segments needs sig_name or n_sig")
    return pair[0], pair[1], (1,) * pair[0], None


def _quality_legacy_multirecord(
    rec: MultiRecord, opts: _QualityOptions
) -> dict[str, SignalQuality]:
    fs = _require_real(rec.fs, "fs", True)
    seg_lens = _resolve_multirecord_lengths(rec)
    is_var = rec.layout == "variable" or (
        rec.layout is None and len(seg_lens) > 0 and seg_lens[0] == 0
    )
    if is_var and (len(rec.segments) == 0 or seg_lens[0] != 0):
        raise ValueError("Variable-layout MultiRecord requires seg_len[0] == 0")
    pairs = list(
        zip(rec.segments[1:], seg_lens[1:]) if is_var else zip(rec.segments, seg_lens)
    )
    entries, loaded = _load_multirecord_entries(pairs, fs)
    n_sig, names, spfs, layout_rec = _multirecord_master(rec, is_var, pairs, loaded)
    chunks = _collect_segment_chunks(entries, is_var, names, spfs)
    if n_sig == 0:
        return {}
    fb_kind = next(iter(loaded.values()))[0] if loaded else "physical"
    fbs = [
        _meta_from_legacy(layout_rec, i, fb_kind) if layout_rec else None
        for i in range(n_sig)
    ]
    return _evaluate_channels(names, fs, spfs, chunks, fbs, opts)
