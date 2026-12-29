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


def test_mrgann_simultaneous_order_matches_mrgann(tmp_path, monkeypatch):
    """Simultaneous annotations are merged in WFDB C's order when channels differ."""
    if shutil.which("mrgann") is None:
        pytest.skip("mrgann is not installed")
    monkeypatch.chdir(tmp_path)
    samples = np.arange(1, 101) * 100
    for extension, symbol in (("one", "N"), ("two", "V")):
        annotation = wfdb.Annotation(
            record_name="rec",
            extension=extension,
            sample=samples,
            symbol=[symbol] * len(samples),
            fs=250,
        )
        wfdb.write_annotations(f"rec.{extension}", annotation)

    subprocess.run(
        "mrgann -r rec -i one two -o ref -c 0 -C 1".split(),
        capture_output=True,
        check=True,
    )
    reference = wfdb.read_annotations("rec.ref")
    merged = wfdb.mrgann(  # noqa: TID251
        "rec.one", "rec.two", chan1=0, chan2=1
    )

    np.testing.assert_array_equal(merged.sample, reference.sample)
    np.testing.assert_array_equal(merged.chan, reference.chan)
    assert merged.symbol == reference.symbol
