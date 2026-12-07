"""Compare selected reads with the WFDB Software Package."""

import io
import shutil
import subprocess

import numpy as np
import pytest

import wfdb


def test_variable_layout_digital_matches_rdsamp():
    """A boundary window uses WFDB C's digital calibration and rounding."""
    if shutil.which("rdsamp") is None:
        pytest.skip("rdsamp is not installed")
    path = "sample-data/multi-segment/s00001/s00001-2896-10-10-00-31"
    first, last = 2225802, 2225810
    result = subprocess.run(
        ["rdsamp", "-r", path, "-f", f"s{first}", "-t", f"s{last}"],
        capture_output=True,
        text=True,
        check=True,
    )
    reference = np.loadtxt(io.StringIO(result.stdout), dtype=np.int64)
    np.testing.assert_array_equal(reference[:, 0], np.arange(first, last))

    read = wfdb.read_record(
        path, kind="digital", layout="uniform", start=first, stop=last
    )
    values = read.signals.values
    mask = np.ma.getmaskarray(values)
    np.testing.assert_array_equal(mask, reference[:, 1:] == -32768)
    np.testing.assert_array_equal(np.ma.getdata(values)[~mask], reference[:, 1:][~mask])
