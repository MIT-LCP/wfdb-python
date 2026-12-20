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


def _signal_lines(path):
    lines = path.read_text().splitlines()
    return [line.split() for line in lines[1:] if not line.startswith("#")]


@pytest.mark.parametrize(
    ("samples", "checksum"),
    [([0, 32767, 1], -32768), ([-2047, 0, 0], -2047), ([1, 2, 3], 6)],
)
def test_checksums_are_written_as_signed_16_bit_integers(tmp_path, samples, checksum):
    _write(tmp_path, d_signal=np.array(samples).reshape(-1, 1))
    assert int(_signal_lines(tmp_path / "rec.hea")[0][6]) == checksum
    record = wfdb.rdrecord(str(tmp_path / "rec"))
    assert record.checksum == [checksum]


def test_unsigned_checksums_are_rewritten_as_signed(tmp_path):
    """A record that declares an unsigned checksum is rewritten with its signed form."""
    record = wfdb.rdrecord("sample-data/test01_00s_skewframe", physical=False)
    assert record.checksum[2] == 65135
    record.wrsamp(write_dir=str(tmp_path))
    assert int(_signal_lines(tmp_path / "test01_00s_skewframe.hea")[2][6]) == -401


def test_comments_are_written_after_the_hash(tmp_path):
    _write(tmp_path, comments=["Age: 58", "#hash"])
    lines = (tmp_path / "rec.hea").read_text().splitlines()
    assert lines[-2:] == ["#Age: 58", "##hash"]
    assert wfdb.read_header(tmp_path / "rec").comments == ("Age: 58", "#hash")


def test_negative_annotation_numbers_are_written(tmp_path):
    wfdb.wrann(
        "rec",
        "atr",
        np.array([10, 20, 30]),
        label_store=np.array([1, 1, 14]),
        subtype=np.array([-1, 0, -128]),
        num=np.array([0, -2, -128]),
        write_dir=str(tmp_path),
    )
    annotation = wfdb.rdann(str(tmp_path / "rec"), "atr")
    assert list(annotation.num) == [0, -2, -128]
    assert list(annotation.subtype) == [-1, 0, -128]


@pytest.mark.parametrize("num", [-129, 128])
def test_annotation_numbers_outside_8_bits_are_rejected(tmp_path, num):
    with pytest.raises(ValueError, match="from -128 to 127"):
        wfdb.wrann(
            "rec",
            "atr",
            np.array([10]),
            label_store=np.array([1]),
            num=np.array([num]),
            write_dir=str(tmp_path),
        )
