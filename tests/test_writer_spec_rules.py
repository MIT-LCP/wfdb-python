"""Writers reject values that the WFDB specification does not allow."""

import numpy as np
import pytest

import wfdb

INVALID_NAMES = ["-x", "r" * 51, "réc", "a b", "a.b"]


def _write(tmp_path, name="rec", **fields):
    args = {
        "fs": 250,
        "units": ["mV"],
        "sig_name": ["ecg"],
        "d_signal": np.array([[0], [1], [2]]),
        "fmt": ["16"],
        "adc_gain": [200.0],
        "baseline": [0],
    }
    args.update(fields)
    wfdb.wrsamp(name, write_dir=str(tmp_path), **args)


@pytest.mark.parametrize("name", ["r" * 50, "_x", "a-b", "100"])
def test_valid_record_names_are_written(tmp_path, name):
    _write(tmp_path, name)
    assert wfdb.read_header(tmp_path / name).record_name == name


@pytest.mark.parametrize("name", INVALID_NAMES)
def test_invalid_record_names_are_rejected(tmp_path, name):
    with pytest.raises(ValueError, match="record_name"):
        _write(tmp_path, name)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("name", INVALID_NAMES)
def test_write_record_rejects_invalid_record_names(tmp_path, name):
    record = wfdb.read_record(
        "sample-data/100", kind="digital", layout="uniform", stop=10
    )
    with pytest.raises(ValueError, match="record_name"):
        wfdb.write_record(tmp_path / name, record)
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("name", ["-x", "r" * 51, "réc"])
def test_annotation_record_names_are_checked(tmp_path, name):
    with pytest.raises(ValueError, match="record_name"):
        wfdb.wrann(name, "atr", np.array([10]), ["N"], write_dir=str(tmp_path))


@pytest.mark.parametrize(
    ("fields", "message"),
    [
        ({"units": [""]}, "units strings may not be empty"),
        ({"adc_gain": [float("inf")]}, "adc_gain values must be positive finite"),
        ({"adc_gain": [float("nan")]}, "adc_gain values must be positive finite"),
        ({"comments": ["a\nb"]}, "comments may not contain"),
        ({"comments": ["a\tb"]}, "comments may not contain"),
    ],
)
def test_invalid_signal_fields_and_comments_are_rejected(tmp_path, fields, message):
    with pytest.raises(ValueError, match=message):
        _write(tmp_path, **fields)
    assert list(tmp_path.iterdir()) == []
