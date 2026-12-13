"""Check which annotations contribute to waveform averages."""

import numpy as np
import pytest

import wfdb
from wfdb import processing


def _average(tmp_path, samples, symbols, *, custom_labels=None, **kwargs):
    # At offset zero the signal equals the sample index, so the mean identifies
    # the selected annotations.
    wfdb.wrsamp(
        "beats",
        fs=100,
        units=["mV"],
        sig_name=["ECG"],
        d_signal=np.arange(100)[:, None],
        fmt=["16"],
        adc_gain=[1],
        baseline=[0],
        write_dir=tmp_path,
    )
    wfdb.wrann(
        "beats",
        "atr",
        np.array(samples),
        symbol=symbols,
        custom_labels=custom_labels,
        write_dir=tmp_path,
    )
    result = processing.sigavg(
        str(tmp_path / "beats"),
        "atr",
        start_range=0,
        stop_range=0.01,
        return_df=True,
        **kwargs,
    )
    return result["ECG"].iloc[0]


@pytest.mark.parametrize(
    "selection, expected",
    [
        ("all", 15),  # Only N and B are beats.
        ("t", 40),
        (["N", "t"], 25),
        (["N", "B", "t", ")"], 37.5),
    ],
)
def test_sigavg_uses_annotation_codes(tmp_path, selection, expected):
    # Explicit symbols replace the default set of beats, as in sigavg -p.
    mean = _average(
        tmp_path, [10, 20, 40, 80], ["N", "B", "t", ")"], ann_type=selection
    )
    assert mean == expected


@pytest.mark.parametrize(
    "symbols, selection",
    [
        (["+", "N", "V"], "all"),
        (["N", "+", "V"], "all"),
        (["N", "V", "V"], "V"),
        (["N", "t", "t"], "t"),
    ],
)
def test_sigavg_uses_each_annotations_own_symbol(tmp_path, symbols, selection):
    assert _average(tmp_path, [10, 10, 40], symbols, ann_type=selection) == 25


def test_sigavg_respects_renamed_beat(tmp_path):
    labels = [(1, "Z", "Renamed beat"), (42, "Y", "Other event")]
    assert _average(tmp_path, [10, 20], ["Z", "Y"], custom_labels=labels) == 10


def test_sigavg_default_stop_includes_last_beat(tmp_path):
    # Converting sample 29 to seconds and back at 100 Hz truncates to 28.
    assert _average(tmp_path, [10, 29], ["N", "N"]) == 19.5


def test_sigavg_stop_time_excludes_annotation_at_stop(tmp_path):
    assert _average(tmp_path, [10, 20], ["N", "N"], stop_time=0.2) == 10


def test_sigavg_rounds_time_limits_to_nearest_sample(tmp_path):
    # At 100 Hz, 0.125 s rounds up to 13 and 0.29 * 100 is just below 29.
    mean = _average(
        tmp_path, [12, 13, 28], ["N", "N", "N"], start_time=0.125, stop_time=0.29
    )
    assert mean == 20.5


def test_sigavg_time_range_and_symbol_filter(tmp_path):
    mean = _average(
        tmp_path,
        [5, 10, 15, 20, 25, 30],
        ["N", "V", "N", "V", "N", "N"],
        start_time=0.1,
        stop_time=0.2,
        ann_type="N",
    )
    assert mean == 15
