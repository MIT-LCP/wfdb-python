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


@pytest.mark.parametrize("selection", ["all", ["N", "B", "t", ")"]])
def test_sigavg_uses_annotation_codes(tmp_path, selection):
    # B (25) is a beat. The T peak (27) and waveform end (40) are not.
    mean = _average(
        tmp_path, [10, 20, 40, 80], ["N", "B", "t", ")"], ann_type=selection
    )
    assert mean == 15


@pytest.mark.parametrize(
    "symbols, selection",
    [
        (["+", "N", "V"], "all"),
        (["N", "+", "V"], "all"),
        (["N", "V", "V"], "V"),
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
