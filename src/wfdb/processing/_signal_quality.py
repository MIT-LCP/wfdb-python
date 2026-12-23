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
from wfdb.io.segment_values import SegmentedRecordData
from wfdb.io.signal_values import ExpandedSignals, RecordData

__all__ = ["QualityInterval", "SignalQuality", "signal_quality"]

_DEFAULT_ADC_GAIN = 200.0
_Bounds = tuple[float | None, float | None]
_Cal = tuple[float, float]
_LimitMap = Mapping[str, _Bounds]


@dataclass(frozen=True, slots=True)
class QualityInterval:
    """A half-open sample interval ``[start, stop)`` with a quality issue.

    Attributes
    ----------
    start, stop : int
        Inclusive start and exclusive end indices relative to the loaded view.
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

    Attributes
    ----------
    missing, flat, clipped, out_of_range : float or None
        Fractions over ``n_samples``, or ``None`` if disabled/indeterminable/empty.
    min, max, mean, std : float or None
        Valid-sample stats (``ddof=0``), or ``None`` if ``n_valid == 0``.
    n_samples, n_valid : int
        Total and non-missing sample counts in the channel's loaded view.
    fs : float
        Effective sampling frequency of the channel in Hz.
    units : str or None
        Consistent physical unit label, or ``None`` if unknown, mixed, or ADU.
    intervals : dict of str to tuple of QualityInterval, optional
        Metric-to-intervals map when ``include_intervals=True``, else ``None``.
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
    clipped_ok: bool


@dataclass(frozen=True, slots=True)
class _QualityOptions:
    flat_sec: float | None
    clipped_samples: int | None
    limits: _LimitMap
    unit_limits: _LimitMap
    include_intervals: bool


def signal_quality(
    record: RecordData | SegmentedRecordData,
    *,
    flat_duration: float | datetime.timedelta | None = 2.0,
    clipped_samples: int | None = 3,
    limits: _LimitMap | None = None,
    unit_limits: _LimitMap | None = None,
    include_intervals: bool = False,
) -> dict[str, SignalQuality]:
    """Compute per-channel signal quality metrics for a WFDB record.

    Parameters
    ----------
    record : RecordData or SegmentedRecordData
        Record from :func:`wfdb.read_record` or :func:`wfdb.read_segments`.
    flat_duration : float, datetime.timedelta, or None, optional
        Minimum positive finite duration (seconds or ``timedelta``) of equal
        valid samples counted as flat, or ``None`` to disable. Default ``2.0``.
    clipped_samples : int or None, optional
        Minimum number of consecutive samples at the lowest or highest value
        the signal can store that count as clipped, or ``None`` to disable.
        Default ``3``.
    limits, unit_limits : mapping of str to tuple, optional
        Case-sensitive inclusive ``(low, high)`` physical bounds (one endpoint
        may be ``None``) by channel key/name or unit. ``limits`` wins.
    include_intervals : bool, optional
        If ``True``, populate ``SignalQuality.intervals``. Default ``False``.

    Returns
    -------
    dict of str to SignalQuality
        Summaries in record order (empty/duplicate names disambiguated).

    Raises
    ------
    TypeError
        If ``record`` is unsupported or limit mappings/keys have wrong types.
    ValueError
        If ``fs``, thresholds, limits, or internal record layout are invalid.

    Notes
    -----
    The record is not modified.

    Samples are missing if they are ``NaN`` or infinite, masked, in a gap
    between segments, or in a segment that does not have the channel.

    A run of equal samples is flat if it lasts at least ``flat_duration``,
    and has at least 2 samples. A run of samples is clipped if every sample
    in it is at the lowest value, or every sample at the highest value, that
    the signal can store, and it has at least ``clipped_samples`` samples.
    That range is the range of the signal's format, narrowed by its ADC
    resolution if given. A missing sample ends a run. Runs continue from one
    segment to the next if there is no gap between them.

    Statistics are in physical units, including for digital records whose
    signals have an ADC gain. Digital signals without an ADC gain are
    summarized in ADC units, with ``units`` and ``out_of_range`` set to
    ``None``.

    The limits for ``out_of_range`` are taken from ``limits`` by the
    channel's key in the result, then by its name, and otherwise from
    ``unit_limits`` by its units.

    A record from :func:`wfdb.read_record` with a variable layout has no
    single range for each signal, so ``clipped`` is ``None``. Read it with
    :func:`wfdb.read_segments` to check for clipping.

    Examples
    --------
    >>> import wfdb
    >>> from wfdb.processing import signal_quality
    >>> record = wfdb.read_record("sample-data/100", stop=2000, layout="uniform")
    >>> summary = signal_quality(record, unit_limits={"mV": (-5.0, 5.0)})
    >>> summary["MLII"].missing
    0.0
    """
    if not isinstance(record, (RecordData, SegmentedRecordData)):
        raise TypeError(
            "record must be a RecordData or SegmentedRecordData, "
            f"got {type(record).__name__}"
        )
    raw_flat = (
        flat_duration.total_seconds()
        if isinstance(flat_duration, datetime.timedelta)
        else flat_duration
    )
    opts = _QualityOptions(
        None if raw_flat is None else _require_real(raw_flat, "flat_duration", True),
        None
        if clipped_samples is None
        else _require_int(clipped_samples, "clipped_samples", 1),
        _validate_limits(limits, "limits"),
        _validate_limits(unit_limits, "unit_limits"),
        bool(include_intervals),
    )
    if isinstance(record, SegmentedRecordData):
        return _quality_segmented_record_data(record, opts)
    fs = _require_real(record.metadata.fs, "fs", True)
    if record.metadata.n_signals == 0:
        return {}
    names, spfs, arrs, metas = _record_data_payload(record)
    chunks = [[(len(a), a, m)] for a, m in zip(arrs, metas)]
    return {
        k: _eval_channel(k, names[i], float(fs * spfs[i]), chunks[i], metas[i], opts)
        for i, k in enumerate(_resolve_channel_keys(names))
    }


def _is_seq(val: object) -> bool:
    return isinstance(val, Sequence) and not isinstance(val, (str, bytes, bytearray))


def _as_finite_float(val: object) -> float | None:
    if isinstance(val, (bool, np.bool_)) or not isinstance(val, numbers.Real):
        return None
    try:
        res = float(val)
    except OverflowError:
        return None
    return res if math.isfinite(res) else None


def _require_real(val: object, name: str, positive: bool = False) -> float:
    if (res := _as_finite_float(val)) is None or (positive and res <= 0.0):
        raise ValueError(f"{name} is invalid: {val!r}")
    return res


def _require_int(val: object, name: str, min_val: int = 0) -> int:
    if not isinstance(val, (bool, np.bool_)):
        try:
            res = int(operator.index(val))
        except TypeError:
            res = min_val - 1
        if res >= min_val:
            return res
    raise ValueError(f"{name} must be an integer >= {min_val}, got {val!r}")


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
        lo, hi = (
            None if b is None else _require_real(b, f"{name}[{key!r}]") for b in bounds
        )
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
        key = base
        if key in used:
            n = 2
            while (key := f"{base}_{n}") in used or rem[key] > 0:
                n += 1
        used.add(key)
        keys.append(key)
    return keys


def _digital_bounds(
    fmt: object, adc_res: object, adc_zero: object
) -> tuple[int, int] | None:
    fmt_b = adc_b = None
    if isinstance(fmt, str) and fmt in SAMPLE_VALUE_RANGE:
        lo, hi = SAMPLE_VALUE_RANGE[fmt]
        fmt_b = (lo + 1 if INVALID_SAMPLE_VALUE.get(fmt) == lo else lo, hi)
    if (
        isinstance(adc_res, (int, np.integer))
        and not isinstance(adc_res, (bool, np.bool_))
        and int(adc_res) > 0
    ):
        z = 0 if adc_zero is None else adc_zero
        if isinstance(z, (int, np.integer)) and not isinstance(z, (bool, np.bool_)):
            half = 1 << (int(adc_res) - 1)
            adc_b = (int(z) - half, int(z) + half - 1)
    if fmt_b is None or adc_b is None:
        return fmt_b or adc_b
    lo, hi = max(fmt_b[0], adc_b[0]), min(fmt_b[1], adc_b[1])
    return None if lo > hi else (lo, hi)


def _clipped_rails(
    data: np.ndarray, sv: np.ndarray, valid: np.ndarray, n_miss: int, meta: _ChunkMeta
) -> np.ndarray | None:
    if not meta.clipped_ok:
        return None
    low, high = meta.bounds
    if low == high:
        rails = np.full(len(sv), -1, dtype=np.int8)
    elif meta.kind == "physical":
        gain, base = meta.decode_cal
        lo_f, hi_f = (
            float(v) if v.bit_length() < 1024 else math.copysign(math.inf, v)
            for v in (low, high)
        )
        rails = np.zeros(len(sv), dtype=np.int8)
        with np.errstate(over="ignore", invalid="ignore"):
            d_est = np.rint(sv * gain + base)
            rails[d_est <= lo_f] = -1
            rails[d_est >= hi_f] = 1
    else:
        sub, info = (data if n_miss == 0 else data[valid]), np.iinfo(data.dtype)
        rails = np.zeros(len(sub), dtype=np.int8)
        if low >= info.max or high <= info.min:
            rails.fill(-1 if low >= info.max else 1)
        else:
            if low >= info.min:
                rails[sub <= sub.dtype.type(low)] = -1
            if high <= info.max:
                rails[sub >= sub.dtype.type(high)] = 1
    if n_miss == 0:
        return rails
    out = np.zeros(len(data), dtype=np.int8)
    out[valid] = rails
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


def _rec_mask(
    mask: np.ndarray, off: int, fs: float, keep_iv: bool, iv: list[QualityInterval]
) -> int:
    cnt = int(np.count_nonzero(mask))
    if keep_iv and cnt:
        for s, e in zip(*(x.tolist() for x in _mask_edges(mask))):
            _append_iv(iv, off + s, off + e, fs)
    return cnt


class _RunTracker:
    """Track contiguous runs and cross-chunk tail carry-over for one metric."""

    __slots__ = ("min_len", "fs", "keep_iv", "count", "intervals", "tail")

    def __init__(self, min_len: int | None, fs: float, keep_iv: bool) -> None:
        self.min_len, self.fs, self.keep_iv = min_len, fs, keep_iv
        self.count = 0
        self.intervals: list[QualityInterval] = []
        self.tail: tuple[int, int, object] | None = None

    def _emit(self, a: int, b: int) -> None:
        if self.min_len is not None and b - a >= self.min_len:
            self.count += b - a
            if self.keep_iv:
                self.intervals.append(QualityInterval(a, b, a / self.fs, b / self.fs))

    def flush(self) -> None:
        if self.tail is not None:
            self._emit(self.tail[0], self.tail[1])
            self.tail = None

    def _feed(
        self,
        runs: tuple[np.ndarray, np.ndarray],
        n: int,
        off: int,
        k0: object,
        kn: object,
    ) -> None:
        starts, stops = runs
        tail, lo = self.tail, 0
        if tail and tail[1] == off and k0 is not None and k0 == tail[2]:
            at0 = bool(starts.size and starts[0] == 0)
            p_end = int(stops[0]) if at0 else 1
            if p_end == n:
                self.tail = (tail[0], off + n, tail[2])
                return
            self._emit(tail[0], off + p_end)
            self.tail, lo = None, int(at0)
        else:
            self.flush()
        hi = len(starts)
        if hi > lo and stops[hi - 1] == n:
            self.tail = (off + int(starts[hi - 1]), off + n, kn)
            hi -= 1
        elif kn is not None:
            self.tail = (off + n - 1, off + n, kn)
        if lo < hi:
            s_sl, e_sl = starts[lo:hi], stops[lo:hi]
            lens = e_sl - s_sl
            keep = lens >= self.min_len
            if np.any(keep):
                self.count += int(np.sum(lens[keep]))
                if self.keep_iv:
                    fs = self.fs
                    for s, e in zip(s_sl[keep].tolist(), e_sl[keep].tolist()):
                        a, b = off + s, off + e
                        self.intervals.append(QualityInterval(a, b, a / fs, b / fs))

    def feed_flat(self, valid: np.ndarray, fv: np.ndarray, off: int) -> None:
        same = valid[1:] & valid[:-1] & (fv[1:] == fv[:-1])
        s, r = _mask_edges(same) if np.any(same) else (np.empty(0, np.intp),) * 2
        k0, kn = (
            (fv[0].item() if valid[0] else None),
            (fv[-1].item() if valid[-1] else None),
        )
        self._feed((s, r + 1), len(valid), off, k0, kn)

    def feed_clipped(self, rails: np.ndarray, off: int) -> None:
        nz = np.flatnonzero(rails)
        if not nz.size:
            self.flush()
            return
        brk = np.flatnonzero(
            (nz[1:] != nz[:-1] + 1) | (rails[nz[1:]] != rails[nz[:-1]])
        )
        s = nz[np.concatenate(([0], brk + 1))]
        e = nz[np.concatenate((brk, [nz.size - 1]))] + 1
        self._feed(
            (s, e), len(rails), off, int(rails[0]) or None, int(rails[-1]) or None
        )


def _resolve_limit(
    key: str, raw: str | None, meta: _ChunkMeta, opts: _QualityOptions, adu: bool
) -> _Bounds | None:
    if meta.kind == "digital" and (adu or not meta.cal):
        return None
    if key in opts.limits:
        return opts.limits[key]
    if raw in opts.limits:
        return opts.limits[raw]
    return opts.unit_limits.get(meta.units or "")


def _eval_channel(
    key: str,
    raw: str | None,
    fs: float,
    chunks: Sequence[tuple[int, np.ndarray | None, _ChunkMeta | None]],
    fb: _ChunkMeta | None,
    opts: _QualityOptions,
) -> SignalQuality:
    present = [m for _, _, m in chunks if m is not None]
    has_uncal_d = any(
        m.kind == "digital" and not m.cal and m.fmt != "0" for m in present
    )
    if has_uncal_d and any(m.kind == "physical" for m in present):
        raise ValueError(f"Channel {key!r} mixes physical and uncalibrated digital")
    adu = has_uncal_d or bool(
        not present and fb and fb.kind == "digital" and not fb.cal
    )
    min_flat: int | None = None
    if opts.flat_sec is not None and math.isfinite(ex := opts.flat_sec * fs):
        nr = round(ex)
        ok = math.isclose(ex, nr, rel_tol=1e-9, abs_tol=1e-12)
        min_flat = max(2, int(nr if ok else math.ceil(ex)))
    keep_iv = opts.include_intervals
    flat_rt = _RunTracker(min_flat, fs, keep_iv)
    clip_rt = _RunTracker(opts.clipped_samples, fs, keep_iv)
    n_samples = miss_cnt = oor_cnt = n_valid = 0
    clip_ok = oor_ok = p_clip_ok = p_oor_ok = True
    saw_present = False
    seen_units: set[str | None] = set()
    s_min, s_max, s_mean, s_m2 = math.inf, -math.inf, 0.0, 0.0
    miss_iv: list[QualityInterval] = []
    oor_iv: list[QualityInterval] = []

    for n_s, arr, meta in chunks:
        if arr is None or meta is None:
            if n_s > 0:
                flat_rt.flush()
                clip_rt.flush()
                if keep_iv:
                    _append_iv(miss_iv, n_samples, n_samples + n_s, fs)
                n_samples += n_s
                miss_cnt += n_s
            continue
        n, off = len(arr), n_samples
        saw_present = True
        seen_units.add(meta.units)
        p_clip_ok &= meta.clipped_ok
        limit = _resolve_limit(key, raw, meta, opts, adu)
        p_oor_ok &= limit is not None
        if n == 0:
            continue
        data = np.asarray(np.ma.getdata(arr))
        missing = (
            ~np.isfinite(data)
            if meta.kind == "physical"
            else np.asarray(np.ma.getmaskarray(arr), dtype=bool)
        )
        if meta.kind == "physical" and isinstance(arr, np.ma.MaskedArray):
            missing |= np.asarray(np.ma.getmaskarray(arr), dtype=bool)
        valid = ~missing
        n_miss = _rec_mask(missing, off, fs, keep_iv, miss_iv)
        miss_cnt += n_miss
        n_samples += n
        if n_miss == n:
            flat_rt.flush()
            clip_rt.flush()
            continue
        raw_v = data if n_miss == 0 else data[valid]
        if meta.kind == "physical" or adu or meta.cal is None:
            sv, fv = raw_v.astype(np.float64, copy=False), data
        else:
            gain, base = meta.cal
            with np.errstate(over="ignore"):
                sv = (raw_v.astype(np.float64, copy=False) - base) / gain
            fv = data
            if opts.flat_sec is not None:
                fv = sv if n_miss == 0 else np.zeros(n, dtype=np.float64)
                if n_miss:
                    fv[valid] = sv
        n_b, lo_b, hi_b = len(sv), float(np.min(sv)), float(np.max(sv))
        mean_b = float(np.mean(sv, dtype=np.float64))
        m2_b = float(np.sum((sv - mean_b) ** 2, dtype=np.float64))
        if n_valid == 0:
            n_valid, s_min, s_max, s_mean, s_m2 = n_b, lo_b, hi_b, mean_b, m2_b
        else:
            n_ab, d_m = n_valid + n_b, mean_b - s_mean
            s_mean += d_m * (n_b / n_ab)
            s_m2 += m2_b + d_m * d_m * (n_valid * n_b / n_ab)
            n_valid, s_min, s_max = n_ab, min(s_min, lo_b), max(s_max, hi_b)
        if flat_rt.min_len is not None:
            flat_rt.feed_flat(valid, fv, off)
        if clip_rt.min_len is not None and clip_ok:
            rails = _clipped_rails(data, sv, valid, n_miss, meta)
            if rails is None:
                clip_ok, clip_rt.count, clip_rt.tail = False, 0, None
                clip_rt.intervals.clear()
            else:
                clip_rt.feed_clipped(rails, off)
        if oor_ok and limit is None:
            oor_ok, oor_cnt = False, 0
            oor_iv.clear()
        elif oor_ok:
            lo_l, hi_l = limit
            cond = (sv < lo_l if lo_l is not None else False) | (
                sv > hi_l if hi_l is not None else False
            )
            oor = cond if not n_miss else np.zeros(n, dtype=bool)
            if n_miss:
                oor[valid] = cond
            oor_cnt += _rec_mask(oor, off, fs, keep_iv, oor_iv)

    flat_rt.flush()
    clip_rt.flush()
    if adu:
        units = None
    elif saw_present:
        units = next(iter(seen_units)) if len(seen_units) == 1 else None
    else:
        units = fb.units if fb and (fb.kind != "digital" or fb.cal) else None
    if n_valid > 0:
        c_ok, o_ok = clip_ok, oor_ok
    elif saw_present:
        c_ok, o_ok = p_clip_ok, p_oor_ok
    else:
        c_ok = fb.clipped_ok if fb else False
        o_ok = _resolve_limit(key, raw, fb, opts, adu) is not None if fb else False
    d = float(n_samples)
    m_f = miss_cnt / d if n_samples else None
    f_f = flat_rt.count / d if n_samples and opts.flat_sec is not None else None
    c_f = clip_rt.count / d if n_samples and clip_rt.min_len and c_ok else None
    o_f = oor_cnt / d if n_samples and o_ok else None
    fracs = (m_f, f_f, c_f, o_f)
    if n_valid:
        mean_v = s_min if s_min == s_max else s_mean
        std_v = 0.0 if s_min == s_max else math.sqrt(max(0.0, s_m2 / n_valid))
        stat_vals = (s_min, s_max, mean_v, std_v)
    else:
        stat_vals = (None, None, None, None)
    iv = None
    if keep_iv:
        iv = {
            "missing": tuple(miss_iv) if m_f is not None else (),
            "flat": tuple(flat_rt.intervals) if f_f is not None else (),
            "clipped": tuple(clip_rt.intervals) if c_f is not None else (),
            "out_of_range": tuple(oor_iv) if o_f is not None else (),
        }
    return SignalQuality(*fracs, *stat_vals, n_samples, n_valid, fs, units, iv)


def _meta_from_channel(
    ch: ChannelMetadata, kind: str, allow_uncal: bool, allow_bounds: bool = True
) -> _ChunkMeta:
    log, sto = ch.logical, ch.storage
    g, b = _as_finite_float(log.adc_gain), _as_finite_float(log.baseline)
    cal = (g, b) if g and g > 0.0 and b is not None else None
    uncal_p = not cal and allow_uncal and kind == "physical" and log.adc_gain is None
    dec = (_DEFAULT_ADC_GAIN, b) if uncal_p and b is not None else cal
    bounds = (
        _digital_bounds(sto.format, sto.adc_res, sto.adc_zero) if allow_bounds else None
    )
    units = log.units if isinstance(log.units, str) and log.units else None
    clipped_ok = bounds is not None and (kind == "digital" or dec is not None)
    return _ChunkMeta(kind, sto.format, bounds, cal, dec, units, clipped_ok)


def _meta_from_record_data(rec: RecordData, ch_idx: int) -> _ChunkMeta:
    hdr, kind = rec.source_header, rec.signals.kind
    is_multi = isinstance(hdr, MultiSegmentHeader)
    allow_uncal = not rec.source_segments and isinstance(hdr, SingleSegmentHeader)
    if not allow_uncal and is_multi and hdr.layout == "fixed":
        sh, sel = rec.source_signal_header, rec.source_selection
        if (
            isinstance(sh, SingleSegmentHeader)
            and sel
            and len(sel.channels) == rec.metadata.n_signals
        ):
            si = sel.channels[ch_idx]
            allow_uncal = 0 <= si < len(sh.signals) and sh.signals[si].adc_gain is None
    allow_b = not (is_multi and hdr.layout == "variable")
    return _meta_from_channel(rec.metadata.channels[ch_idx], kind, allow_uncal, allow_b)


def _record_data_payload(
    sd: RecordData,
) -> tuple[list[str | None], tuple[int, ...], Sequence[np.ndarray], list[_ChunkMeta]]:
    n_s, exp = sd.metadata.n_signals, isinstance(sd.signals, ExpandedSignals)
    vals = sd.signals.values
    arrs = vals if exp else [vals[:, i] for i in range(n_s)]
    spfs = sd.signals.samples_per_frame if exp else (1,) * n_s
    metas = [_meta_from_record_data(sd, i) for i in range(n_s)]
    return [s.name for s in sd.metadata.signals], spfs, arrs, metas


def _quality_segmented_record_data(
    rec: SegmentedRecordData, opts: _QualityOptions
) -> dict[str, SignalQuality]:
    meta, sel = rec.metadata, rec.source_selection
    fs = _require_real(meta.fs, "fs", True)
    s0 = _require_int(sel.start, "source_selection.start")
    s1 = _require_int(sel.stop, "source_selection.stop")
    if s1 < s0 or meta.n_frames != s1 - s0:
        raise ValueError("SegmentedRecordData n_frames/source_selection mismatch")
    n_sig, raw_spf = meta.n_signals, meta.samples_per_frame
    spfs = (1,) * n_sig
    if raw_spf is not None:
        if not _is_seq(raw_spf) or len(raw_spf) != n_sig:
            raise ValueError("samples_per_frame length does not match channel count")
        spfs = tuple(
            1 if x is None else _require_int(x, f"spf[{i}]", 1)
            for i, x in enumerate(raw_spf)
        )
    names, is_var = meta.channel_names, rec.layout != "fixed"
    chunks: list[list[tuple[int, np.ndarray | None, _ChunkMeta | None]]] = [
        [] for _ in range(n_sig)
    ]

    def _add_gap(frames: int) -> None:
        if frames > 0:
            for ci, spf in enumerate(spfs):
                chunks[ci].append((frames * spf, None, None))

    prev = s0
    for idx, seg in enumerate(rec.segments):
        a = _require_int(seg.master_start, f"segments[{idx}].master_start")
        b = _require_int(seg.master_stop, f"segments[{idx}].master_stop")
        if a > b or a < s0 or b > s1 or a < prev:
            raise ValueError(f"segments[{idx}] range [{a}, {b}) is invalid")
        _add_gap(a - prev)
        sd, frames, prev = seg.data, b - a, b
        if sd is None:
            _add_gap(frames)
            continue
        if (
            not isinstance(sd, RecordData)
            or sd.metadata.n_frames != frames
            or _require_real(sd.metadata.fs, "fs", True) != fs
            or (meta.kind and sd.signals.kind != meta.kind)
            or (
                meta.signal_layout is not None
                and isinstance(sd.signals, ExpandedSignals)
                != (meta.signal_layout == "expanded")
            )
        ):
            raise ValueError(f"segments[{idx}].data is invalid or mismatched")
        s_names, s_spfs, s_arrs, s_metas = _record_data_payload(sd)
        if not is_var and len(s_arrs) != n_sig:
            raise ValueError("Fixed-layout segment channel count must match master")
        if frames <= 0:
            continue
        by_name: dict[str | None, list[int]] = {}
        for j, nm in enumerate(s_names if is_var else ()):
            by_name.setdefault(nm, []).append(j)
        for ci, nm in enumerate(names):
            loc = (by_name[nm].pop(0) if by_name.get(nm) else None) if is_var else ci
            if loc is None:
                chunks[ci].append((frames * spfs[ci], None, None))
            elif s_spfs[loc] != spfs[ci]:
                raise ValueError("Segment samples_per_frame does not match master")
            else:
                chunks[ci].append((len(s_arrs[loc]), s_arrs[loc], s_metas[loc]))
    _add_gap(s1 - prev)
    if n_sig == 0:
        return {}
    kind, chans = meta.kind or "physical", meta.channels
    fbs = [
        _meta_from_channel(chans[i], kind, True) if i < len(chans) else None
        for i in range(n_sig)
    ]
    return {
        k: _eval_channel(k, names[i], float(fs * spfs[i]), chunks[i], fbs[i], opts)
        for i, k in enumerate(_resolve_channel_keys(names))
    }
