"""Dynamic-range regressions for signal normalization."""

from datetime import date, timedelta
from decimal import Decimal
from fractions import Fraction

import numpy as np
import pytest

import wfdb
from wfdb import processing


@pytest.mark.parametrize("dtype", [np.int8, np.int16, np.int32, np.int64])
@pytest.mark.parametrize("bounds", [(-1, 1), (0, 1), (-3, 7)])
def test_signed_integer_full_range(dtype, bounds):
    info = np.iinfo(dtype)
    sig = np.array([info.min + 1, 0, info.max], dtype=dtype)
    original = sig.copy()
    with np.errstate(over="raise", divide="raise", invalid="raise"):
        result = processing.normalize_bound(sig, *bounds)
    np.testing.assert_allclose(result, [bounds[0], sum(bounds) / 2, bounds[1]])
    np.testing.assert_array_equal(sig, original)


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.uint32, np.uint64])
def test_unsigned_integer_full_range(dtype):
    info = np.iinfo(dtype)
    sig = np.array([0, info.max], dtype=dtype)
    np.testing.assert_allclose(processing.normalize_bound(sig, -1, 1), [-1, 1])


def test_normalize_digital_record(tmp_path):
    digital = np.array([[-30000], [0], [30000]], dtype=np.int16)
    wfdb.wrsamp(
        "normalize",
        fs=250,
        units=["mV"],
        sig_name=["ECG"],
        d_signal=digital,
        fmt=["16"],
        adc_gain=[200],
        baseline=[0],
        write_dir=str(tmp_path),
    )
    record = wfdb.rdrecord(str(tmp_path / "normalize"), physical=False, return_res=16)
    with np.errstate(over="raise"):
        result = processing.normalize_bound(record.d_signal[:, 0], -1, 1)
    np.testing.assert_allclose(result, [-1, 0, 1])


def test_float_signal_retains_formula():
    sig = np.array([-3.5, -0.25, 1.75, 4.5])
    lb, ub = -3, 7
    mid = ub - (ub - lb) / 2
    lo, hi = np.min(sig), np.max(sig)
    center = hi - (hi - lo) / 2
    coef = (ub - lb) / (hi - lo)
    expected = sig * coef - center * coef + mid
    np.testing.assert_allclose(processing.normalize_bound(sig, lb, ub), expected)


@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64])
def test_float_signal_spanning_zero_maps_extrema(dtype):
    sig = np.array([-1, 0, 0.75 * np.finfo(dtype).eps], dtype=dtype)
    result = processing.normalize_bound(sig)
    np.testing.assert_array_equal(result[[0, -1]], [0, 1])


def test_masked_float_signal_spanning_zero_keeps_mask():
    sig = np.ma.array(
        [-3.5, -0.25, 4.5, 64], dtype=np.float32, mask=[False, False, False, True]
    )
    result = processing.normalize_bound(sig)
    np.testing.assert_array_equal(result.mask, sig.mask)
    np.testing.assert_allclose(result.compressed(), [0, 0.40625, 1])


@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64])
@pytest.mark.parametrize("sign", [-1, 1])
@pytest.mark.parametrize("bounds", [(0, 1), (2, -1)])
def test_float_signal_with_small_variations(dtype, sign, bounds):
    # The midpoint between the two extrema is not a representable sample.
    sig = sign * (1 + np.arange(4, dtype=dtype) * np.finfo(dtype).eps)
    original = sig.copy()
    expected = np.linspace(*bounds, 4)
    if sign < 0:
        expected = expected[::-1]
    result = processing.normalize_bound(sig, *bounds)
    np.testing.assert_allclose(result, expected, atol=np.finfo(dtype).eps)
    np.testing.assert_array_equal(sig, original)


@pytest.mark.parametrize("scalar", [Fraction, Decimal])
@pytest.mark.parametrize("typed_bounds", [False, True])
@pytest.mark.parametrize(("lb", "ub", "middle"), [(0, 1, (1, 3)), (2, -1, (1, 1))])
def test_numeric_object_signal_spanning_zero(scalar, typed_bounds, lb, ub, middle):
    sig = np.array([scalar(-1), scalar(0), scalar(2)], dtype=object)
    original = sig.copy()
    bounds = (scalar(lb), scalar(ub)) if typed_bounds else (lb, ub)
    result = processing.normalize_bound(sig, *bounds)
    np.testing.assert_array_equal(
        result, [scalar(lb), scalar(middle[0]) / scalar(middle[1]), scalar(ub)]
    )
    assert isinstance(result[1], scalar)
    np.testing.assert_array_equal(sig, original)


def test_boolean_signal_retains_previous_behavior():
    with pytest.raises(TypeError):
        processing.normalize_bound(np.array([False, True]))
    np.testing.assert_array_equal(
        processing.normalize_bound(np.array([True, True])), [0.5, 0.5]
    )


@pytest.mark.parametrize(
    "sig",
    [
        np.array(["2026-01-01", "2026-01-02"], dtype="datetime64[D]"),
        np.array([date(2026, 1, 1), date(2026, 1, 2)], dtype=object),
        np.array([timedelta.min, timedelta.max], dtype=object),
    ],
)
def test_date_and_duration_signals_are_not_normalized(sig):
    with pytest.raises(TypeError):
        processing.normalize_bound(sig)


def test_integer_list_input():
    np.testing.assert_allclose(
        processing.normalize_bound([-30000, 0, 30000], -1, 1), [-1, 0, 1]
    )


@pytest.mark.parametrize(
    "sig",
    [
        np.array([2**53, 2**53 + 1, 2**53 + 2], dtype=np.int64),
        np.array([-(2**63), -(2**63) + 1, -(2**63) + 2], dtype=np.int64),
        np.array([2**64 - 3, 2**64 - 2, 2**64 - 1], dtype=np.uint64),
    ],
)
def test_large_integer_offset_preserves_small_differences(sig):
    original = sig.copy()
    with np.errstate(over="raise", divide="raise", invalid="raise"):
        result = processing.normalize_bound(sig, 0, 1)
    np.testing.assert_array_equal(result, [0, 0.5, 1])
    np.testing.assert_array_equal(sig, original)


@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64])
@pytest.mark.parametrize("bounds", [(0, 1), (7, -1)])
def test_float_range_exceeds_dtype(dtype, bounds):
    limit = np.finfo(dtype).max
    sig = np.array([-limit, 0, limit], dtype=dtype)
    original = sig.copy()
    with np.errstate(over="raise", divide="raise", invalid="raise"):
        result = processing.normalize_bound(sig, *bounds)
    np.testing.assert_array_equal(result, [bounds[0], sum(bounds) / 2, bounds[1]])
    assert result.dtype == sig.dtype
    np.testing.assert_array_equal(sig, original)


@pytest.mark.parametrize("byteorder", ["=", "S"])
def test_float16_range_rounds_to_infinity(byteorder):
    # The exact range is 65520, halfway between 65504 and 65536.
    sig = np.array([-48, 65472], dtype=np.dtype(np.float16).newbyteorder(byteorder))
    with np.errstate(over="raise", invalid="raise"):
        result = processing.normalize_bound(sig)
    np.testing.assert_array_equal(result, [0, 1])


def test_masked_float_range_exceeds_dtype():
    limit = np.finfo(np.float64).max
    sig = np.ma.array([-limit, 0, limit, limit], mask=[False, False, False, True])
    with np.errstate(over="raise", invalid="raise"):
        result = processing.normalize_bound(sig, 4, 12)
    np.testing.assert_array_equal(result.mask, sig.mask)
    np.testing.assert_array_equal(result.compressed(), [4, 8, 12])


def test_large_integer_list_offset():
    sig = [2**53, 2**53 + 1, 2**53 + 2]
    np.testing.assert_array_equal(processing.normalize_bound(sig), [0, 0.5, 1])


@pytest.mark.parametrize(
    ("bound_dtype", "lb", "ub"),
    [
        (np.int8, -100, 100),
        (np.int16, -30000, 30000),
        (np.int32, -(2**30), 2**30),
        (np.int64, -(2**62), 2**62),
    ],
)
@pytest.mark.parametrize("signal_dtype", [np.int16, np.float64])
def test_numpy_integer_bounds_do_not_overflow(bound_dtype, lb, ub, signal_dtype):
    sig = np.array([0, 1], dtype=signal_dtype)
    with np.errstate(over="raise", divide="raise", invalid="raise"):
        result = processing.normalize_bound(sig, bound_dtype(lb), bound_dtype(ub))
    np.testing.assert_array_equal(result, [float(lb), float(ub)])


def test_full_range_int64_is_within_integer_bounds():
    """Rounding used to give 100.00000000000001 for an upper bound of 100."""
    info = np.iinfo(np.int64)
    sig = np.array([info.min + 12345, 0, info.max - 6789], dtype=np.int64)
    result = processing.normalize_bound(sig, -1, 100)
    assert result.min() == -1 and result.max() == 100


@pytest.mark.parametrize(
    "dtype", [np.int8, np.int16, np.int32, np.int64, np.uint16, np.float64]
)
@pytest.mark.parametrize(("lb", "ub"), [(0.1, 7.3), (-0.7, 3.0), (7.3, -5.0)])
def test_results_are_within_the_bounds(dtype, lb, ub):
    """Rounding never puts a value past a bound, however they are ordered."""
    rng = np.random.default_rng(0)
    for _ in range(200):
        if np.issubdtype(dtype, np.integer):
            info = np.iinfo(dtype)
            sig = rng.integers(info.min, info.max, 50, dtype=dtype, endpoint=True)
        else:
            sig = rng.normal(0, 10 ** rng.uniform(-3, 6), 50)
        result = processing.normalize_bound(sig, lb, ub)
        assert min(lb, ub) <= result.min() and result.max() <= max(lb, ub)
        assert result.min() == pytest.approx(min(lb, ub))
        assert result.max() == pytest.approx(max(lb, ub))


@pytest.mark.parametrize(
    "sig",
    [
        np.array([5, 5, 5], dtype=np.int16),
        np.array([2**63 - 1] * 2, dtype=np.int64),
        np.array([7.5, 7.5]),
        [3, 3],
        np.array([[4, 4], [4, 4]], dtype=np.uint8),
    ],
)
def test_constant_signal_is_put_in_the_middle(sig):
    """A constant signal has no range: it used to raise or give NaN."""
    with np.errstate(divide="raise", invalid="raise"):
        result = processing.normalize_bound(sig, -1, 3)
    np.testing.assert_array_equal(result, np.full(np.shape(sig), 1.0))


@pytest.mark.parametrize(
    ("lb", "ub", "expected"),
    [
        (np.float32(-3e38), np.float32(3e38), 0.0),
        (np.float16(40000), np.float16(-60000), -10000.0),
        (-1e308, 1e308, 0.0),
        (1e308, 1.5e308, 1.25e308),
        (np.float16(-40000), 120000.0, 40000.0),
    ],
)
def test_constant_signal_with_wide_bounds(lb, ub, expected):
    sig = np.ones(3, dtype=np.float32)
    with np.errstate(over="raise", invalid="raise"):
        result = processing.normalize_bound(sig, lb, ub)
    np.testing.assert_array_equal(result, np.full(3, expected))


def test_constant_masked_signal_stays_masked():
    sig = np.ma.array([4, 4, 9], mask=[False, False, True])
    result = processing.normalize_bound(sig, 0, 1)
    assert isinstance(result, np.ma.MaskedArray)
    assert result.mask.tolist() == [False, False, True]
    np.testing.assert_array_equal(result.compressed(), [0.5, 0.5])


@pytest.mark.parametrize(
    ("dtype", "lb", "ub"),
    [
        (np.float16, -40000, 40000),
        (np.float16, 40000, -40000),
        (np.float32, -3e38, 3e38),
        (np.float32, 3e38, -3e38),
        (np.dtype(">f2"), -40000, 40000),
    ],
)
def test_output_span_exceeds_signal_dtype(dtype, lb, ub):
    sig = np.array([0, 1, 2], dtype=dtype)
    original = sig.copy()
    with np.errstate(over="raise", divide="raise", invalid="raise"):
        result = processing.normalize_bound(sig, lb, ub)
    np.testing.assert_allclose(result, [lb, 0, ub])
    np.testing.assert_array_equal(sig, original)


def test_masked_signal_output_span_exceeds_float16():
    sig = np.ma.array([0, 1, 2, 3], dtype=np.float16, mask=[False, False, False, True])
    with np.errstate(over="raise", divide="raise", invalid="raise"):
        result = processing.normalize_bound(sig, -40000, 40000)
    np.testing.assert_array_equal(result.mask, sig.mask)
    np.testing.assert_allclose(result.compressed(), [-40000, 0, 40000])


def test_numpy_float_bounds_with_overflowing_output_span():
    sig = np.array([0, 1, 2], dtype=np.float32)
    with np.errstate(over="raise", divide="raise", invalid="raise"):
        result = processing.normalize_bound(sig, np.float32(-3e38), np.float32(3e38))
    np.testing.assert_allclose(result, [-3e38, 0, 3e38], rtol=1e-6)
