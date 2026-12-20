"""Signal files that hold fewer frames than their header declares.

The header gives the number of frames, so a signal file that ends early is a
broken record. Reading one must say which file is short, how large it is, and
how large the header needs it to be, instead of failing later in a reshape.
"""

import numpy as np
import pytest

import wfdb

FORMATS = ["16", "24", "32", "212"]
N_SAMPLES = 6


def _write_record(write_dir, fmt):
    """Write a one-channel record of N_SAMPLES frames in the given format."""
    record_name = "short" + fmt
    wfdb.wrsamp(
        record_name=record_name,
        fs=360,
        units=["mV"],
        sig_name=["ECG"],
        p_signal=np.arange(N_SAMPLES, dtype=float).reshape(-1, 1),
        fmt=[fmt],
        adc_gain=[200.0],
        baseline=[0],
        write_dir=str(write_dir),
    )
    return record_name


@pytest.mark.parametrize("fmt", FORMATS)
def test_complete_signal_file_reads(tmp_path, fmt):
    """The record the truncated cases start from must read normally."""
    record_name = _write_record(tmp_path, fmt)
    record = wfdb.rdrecord(str(tmp_path / record_name), physical=False)

    assert record.d_signal.shape == (N_SAMPLES, 1)


@pytest.mark.parametrize("fmt", FORMATS)
def test_signal_file_truncated_at_every_byte(tmp_path, fmt):
    """Every truncation names the file, its size and the size the header needs."""
    record_name = _write_record(tmp_path, fmt)
    dat_path = tmp_path / (record_name + ".dat")
    full_data = dat_path.read_bytes()
    full_size = len(full_data)

    for cut in range(full_size):
        dat_path.write_bytes(full_data[:cut])

        with pytest.raises(ValueError) as excinfo:
            wfdb.rdrecord(str(tmp_path / record_name), physical=False)

        message = str(excinfo.value)
        assert f"'{record_name}.dat'" in message
        assert f"is {cut} bytes" in message
        assert f"needs {full_size} bytes" in message

    dat_path.write_bytes(full_data)
    record = wfdb.rdrecord(str(tmp_path / record_name), physical=False)
    assert record.d_signal.shape == (N_SAMPLES, 1)
