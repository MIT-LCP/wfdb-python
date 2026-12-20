"""Signal files that hold fewer frames than their header declares.

The header gives the number of frames, so a signal file that ends early is a
broken record. Reading one must say which file is short, how large it is, and
how large the header needs it to be, instead of failing later in a reshape.
"""

import shutil

import numpy as np
import pytest

import wfdb

FORMATS = ["16", "24", "32", "212"]
N_SAMPLES = 6


def _record(fmt):
    """Return a one-channel record of N_SAMPLES frames in the given format."""
    return wfdb.Record(
        record_name="short",
        n_sig=1,
        fs=360,
        sig_name=["ECG"],
        units=["mV"],
        fmt=[fmt],
        adc_gain=[200.0],
        baseline=[0],
        d_signal=np.arange(N_SAMPLES, dtype=np.int16).reshape(-1, 1),
    )


@pytest.mark.parametrize("fmt", FORMATS)
def test_complete_signal_file_reads(tmp_path, fmt):
    """The record the truncated cases start from must read normally."""
    wfdb.write_record(tmp_path / "short", _record(fmt))
    record = wfdb.read_record(tmp_path / "short", kind="digital", layout="uniform")

    assert record.signals.values.shape == (N_SAMPLES, 1)


@pytest.mark.parametrize("fmt", FORMATS)
def test_signal_file_truncated_at_every_byte(tmp_path, fmt):
    """Every truncation names the file, its size and the size the header needs."""
    wfdb.write_record(tmp_path / "short", _record(fmt))
    dat_path = tmp_path / "short.dat"
    full_data = dat_path.read_bytes()
    full_size = len(full_data)

    for cut in range(full_size):
        dat_path.write_bytes(full_data[:cut])

        with pytest.raises(ValueError) as excinfo:
            wfdb.read_record(tmp_path / "short", kind="digital", layout="uniform")

        message = str(excinfo.value)
        assert "'short.dat'" in message
        assert f"is {cut} bytes" in message
        assert f"needs {full_size} bytes" in message

    dat_path.write_bytes(full_data)
    record = wfdb.read_record(tmp_path / "short", kind="digital", layout="uniform")
    assert record.signals.values.shape == (N_SAMPLES, 1)


def test_truncated_skewed_signal_file_is_reported(tmp_path):
    """A skewed channel reads to the end of a short file and fills the rest.

    The frames a skew needs come from the file size, so the read does not fail
    on its own: the missing half arrives as invalid samples.
    """
    shutil.copy("sample-data/100skew.hea", tmp_path / "100skew.hea")
    shutil.copy("sample-data/100.dat", tmp_path / "100.dat")
    dat_path = tmp_path / "100.dat"
    full_size = len(dat_path.read_bytes())
    dat_path.write_bytes(dat_path.read_bytes()[: full_size // 2])

    with pytest.raises(ValueError) as excinfo:
        wfdb.read_record(tmp_path / "100skew", kind="physical", layout="uniform")

    message = str(excinfo.value)
    assert "'100.dat'" in message
    assert f"is {full_size // 2} bytes" in message
    assert f"needs {full_size} bytes" in message
