"""Tests for RR interval extraction from annotation files."""

import numpy as np
import pytest

import wfdb
from wfdb import processing


@pytest.fixture
def mixed_annotations(tmp_path):
    wfdb.wrann(
        "mixed",
        "atr",
        np.array([0, 100, 150, 200, 250, 300, 400]),
        symbol=["+", "N", "+", "V", "+", "N", '"'],
        aux_note=["(N", "", "(AFIB", "", "(N", "", "note"],
        fs=100,
        write_dir=str(tmp_path),
    )
    return str(tmp_path / "mixed")


@pytest.mark.parametrize(
    "format, divisor", [(None, 1), ("s", 100), ("m", 6000), ("h", 360000)]
)
def test_ann2rr_ignores_non_beats(mixed_annotations, format, divisor):
    intervals = processing.ann2rr(mixed_annotations, "atr", format=format)
    np.testing.assert_allclose(intervals, np.array([100, 100, 100]) / divisor)
    assert intervals.dtype.kind == ("i" if format is None else "f")


def test_ann2rr_all_annotations(mixed_annotations):
    intervals = processing.ann2rr(mixed_annotations, "atr", all_annotations=True)
    np.testing.assert_array_equal(intervals, [0, 100, 50, 50, 50, 50, 100])


@pytest.mark.parametrize("symbol", list("NLRaVFJASEj/QB?!enfr"))
def test_ann2rr_beat_types(tmp_path, symbol):
    # Include codes above the gaps in the standard annotation label table.
    wfdb.wrann(
        "beats",
        "atr",
        np.array([100, 200]),
        symbol=[symbol, symbol],
        fs=100,
        write_dir=str(tmp_path),
    )
    intervals = processing.ann2rr(str(tmp_path / "beats"), "atr")
    np.testing.assert_array_equal(intervals, [100, 100])


@pytest.mark.parametrize("symbol", list('~|sT*D"=p^t+u[]@x()'))
def test_ann2rr_no_beats(tmp_path, symbol):
    wfdb.wrann(
        "nonbeats",
        "atr",
        np.array([100, 200]),
        symbol=[symbol, symbol],
        fs=100,
        write_dir=str(tmp_path),
    )
    intervals = processing.ann2rr(str(tmp_path / "nonbeats"), "atr")
    assert intervals.shape == (0,)
    assert intervals.dtype == np.int64


@pytest.mark.parametrize("sample", [0, 100])
def test_ann2rr_single_beat(tmp_path, sample):
    wfdb.wrann(
        "single",
        "atr",
        np.array([sample, sample]),
        symbol=["+", "N"],
        fs=100,
        write_dir=str(tmp_path),
    )
    intervals = processing.ann2rr(str(tmp_path / "single"), "atr")
    # The first interval remains measured from time zero, not the first marker.
    np.testing.assert_array_equal(intervals, [sample])


def test_ann2rr_custom_symbol(tmp_path):
    wfdb.wrann(
        "custom",
        "atr",
        np.array([100, 200]),
        symbol=["Z", "Z"],
        custom_labels=[(1, "Z", "Renamed normal beat")],
        fs=100,
        write_dir=str(tmp_path),
    )
    intervals = processing.ann2rr(str(tmp_path / "custom"), "atr")
    np.testing.assert_array_equal(intervals, [100, 100])


def test_ann2rr_print(mixed_annotations, capsys):
    assert processing.ann2rr(mixed_annotations, "atr", as_array=False) is None
    assert capsys.readouterr().out == "100\n100\n100\n"


def test_ann2rr_empty_annotation(monkeypatch):
    ann = wfdb.Annotation(
        record_name="empty",
        extension="atr",
        fs=100,
        sample=np.array([], dtype=np.int64),
        label_store=np.array([], dtype=int),
    )
    monkeypatch.setattr(processing.hr, "rdann", lambda *args, **kwargs: ann)
    for all_annotations in [False, True]:
        intervals = processing.ann2rr("empty", "atr", all_annotations=all_annotations)
        assert intervals.shape == (0,)


def test_ann2rr_sample_record():
    intervals = processing.ann2rr("sample-data/100", "atr")
    np.testing.assert_array_equal(intervals[:3], [77, 293, 292])
    assert len(intervals) == 2273


@pytest.mark.parametrize(
    "start_time, stop_time, expected",
    [
        (None, None, [100, 100, 100]),
        (1.5, None, [50, 100]),
        (None, 2.5, [100, 100]),
        (1.5, 3.0, [50, 100]),
        (2.0, 3.0, [0, 100]),
        (3.5, None, []),
        # Half a sample rounds up, as in WFDB.
        (0.125, None, [87, 100, 100]),
    ],
)
def test_ann2rr_time_range(mixed_annotations, start_time, stop_time, expected):
    # Beats are at 1, 2 and 3 seconds into the record.
    intervals = processing.ann2rr(
        mixed_annotations, "atr", start_time=start_time, stop_time=stop_time
    )
    np.testing.assert_array_equal(intervals, expected)


def test_ann2rr_without_sampling_frequency(tmp_path):
    """An annotation file with no header or time resolution has no fs.

    WFDB C's ``ann2rr -r beats -a atr`` prints 100, 50 and 250 for this file.
    Sample intervals need no sampling frequency; times in seconds do.
    """
    annotation = wfdb.Annotation(
        record_name="beats",
        extension="atr",
        sample=np.array([100, 150, 400]),
        symbol=["N", "V", "N"],
    )
    wfdb.write_annotations(tmp_path / "beats.atr", annotation)
    record = str(tmp_path / "beats")

    intervals = processing.ann2rr(record, "atr")

    np.testing.assert_array_equal(intervals, [100, 50, 250])
    for kwargs in [{"format": "s"}, {"start_time": 1}, {"stop_time": 1}]:
        with pytest.raises(ValueError, match="no sampling frequency"):
            processing.ann2rr(record, "atr", **kwargs)


def test_ann2rr_start_after_stop(mixed_annotations):
    with pytest.raises(ValueError, match="start_time"):
        processing.ann2rr(mixed_annotations, "atr", start_time=2, stop_time=1)


@pytest.mark.parametrize("format", ["t", "T", "S", "sec", "samples", ""])
def test_ann2rr_unknown_format(mixed_annotations, format):
    """An unrecognised format is rejected, not silently read as samples.

    WFDB C's ``ann2rr`` also accepts 't', which prints the time at the end of
    each interval rather than the interval, so it is not a synonym for 's'.
    """
    with pytest.raises(ValueError, match="format must be"):
        processing.ann2rr(mixed_annotations, "atr", format=format)


def test_ann2rr_unknown_format_is_reported_without_a_sampling_frequency(tmp_path):
    """The format is checked before the sampling frequency it would need."""
    annotation = wfdb.Annotation(
        record_name="beats",
        extension="atr",
        sample=np.array([100, 150, 400]),
        symbol=["N", "V", "N"],
    )
    wfdb.write_annotations(tmp_path / "beats.atr", annotation)

    with pytest.raises(ValueError, match="format must be"):
        processing.ann2rr(str(tmp_path / "beats"), "atr", format="t")


@pytest.mark.parametrize(
    "rr, kwargs",
    [
        (np.array([]), {}),
        (np.array([100.0, 120.0]), {"min_rr": 200}),
        (np.array([100.0, 120.0]), {"max_rr": 50}),
        (np.array([0.4, 0.5]), {"min_rr": 1, "rr_units": "seconds"}),
    ],
)
def test_calc_mean_hr_no_intervals(rr, kwargs):
    assert processing.calc_mean_hr(rr, fs=250, **kwargs) == 0


def test_calc_mean_hr_filters():
    rr = np.array([100.0, 150.0, 200.0, 400.0])
    hr = processing.calc_mean_hr(rr, fs=250, min_rr=120, max_rr=300)
    assert hr == pytest.approx(60 * 250 / 175)


@pytest.mark.parametrize("min_rr, max_rr", [(250, None), (None, 250), (250, 250)])
def test_calc_mean_hr_includes_limits(min_rr, max_rr):
    hr = processing.calc_mean_hr([250, 250], fs=250, min_rr=min_rr, max_rr=max_rr)
    assert hr == pytest.approx(60)


@pytest.mark.parametrize("min_rr", [None, 120])
def test_calc_mean_hr_list(min_rr):
    """A list of intervals gives the same result as an array."""
    rr = [100.0, 150.0, 200.0]
    expected = processing.calc_mean_hr(np.array(rr), fs=250, min_rr=min_rr)
    assert processing.calc_mean_hr(rr, fs=250, min_rr=min_rr) == expected
    assert processing.calc_mean_hr([], fs=250, min_rr=min_rr) == 0


def test_calc_rr_includes_limits_after_conversion():
    # Keep both limits, but exclude intervals one sample outside them.
    qrs = np.cumsum([0, 99, 100, 150, 200, 201])
    rr = processing.calc_rr(qrs, fs=200, rr_units="seconds", min_rr=0.5, max_rr=1.0)
    np.testing.assert_array_equal(rr, [0.5, 0.75, 1.0])


def test_calc_rr_validates_units_and_fs():
    qrs = np.array([100, 200, 300])
    with pytest.raises(ValueError, match="qrs_units"):
        processing.calc_rr(qrs, qrs_units="ms")
    with pytest.raises(ValueError, match="rr_units"):
        processing.calc_rr(qrs, rr_units="ms")
    with pytest.raises(ValueError, match="positive sampling frequency"):
        processing.calc_rr(qrs, fs=None, qrs_units="samples", rr_units="seconds")
    with pytest.raises(ValueError, match="positive sampling frequency"):
        processing.calc_rr(qrs, fs=0, qrs_units="samples", rr_units="seconds")


def test_calc_mean_hr_validates_units_and_fs():
    assert processing.calc_mean_hr([1.0, 1.0], rr_units="seconds") == pytest.approx(
        60.0
    )
    assert processing.calc_mean_hr(
        [100, 100], fs=100, rr_units="samples"
    ) == pytest.approx(60.0)
    assert processing.calc_mean_hr([], rr_units="seconds") == 0

    with pytest.raises(ValueError, match="rr_units"):
        processing.calc_mean_hr([1.0], rr_units="ms")
    with pytest.raises(ValueError, match="positive sampling frequency"):
        processing.calc_mean_hr([100], fs=None, rr_units="samples")
    with pytest.raises(ValueError, match="positive sampling frequency"):
        processing.calc_mean_hr([100], fs=-10, rr_units="samples")


def test_calc_rr_validates_arguments_for_short_input():
    with pytest.raises(ValueError, match="qrs_units"):
        processing.calc_rr([5], qrs_units="ms")
    with pytest.raises(ValueError, match="rr_units"):
        processing.calc_rr([], rr_units="ms")
    with pytest.raises(ValueError, match="positive sampling frequency"):
        processing.calc_rr([5], fs=float("nan"), rr_units="seconds")
    with pytest.raises(ValueError, match="positive sampling frequency"):
        processing.calc_rr(
            [100, 200, 300], fs=float("nan"), qrs_units="samples", rr_units="seconds"
        )
    with pytest.raises(ValueError, match="positive sampling frequency"):
        processing.calc_rr(
            [100, 200, 300], fs=float("inf"), qrs_units="samples", rr_units="seconds"
        )


def test_calc_mean_hr_validates_arguments_for_short_input():
    with pytest.raises(ValueError, match="rr_units"):
        processing.calc_mean_hr([], rr_units="ms")
    with pytest.raises(ValueError, match="positive sampling frequency"):
        processing.calc_mean_hr([], fs=float("nan"), rr_units="samples")
    with pytest.raises(ValueError, match="positive sampling frequency"):
        processing.calc_mean_hr([100, 100], fs=float("nan"), rr_units="samples")
    with pytest.raises(ValueError, match="positive sampling frequency"):
        processing.calc_mean_hr([100, 100], fs=float("inf"), rr_units="samples")
