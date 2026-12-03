"""Compare writer output with fixed bytes generated from wfdb 5.17.0."""

import copy
import sys
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import pytest

import wfdb

FIXTURE_ROOT = Path(__file__).parent / "fixtures" / "writer_bytes"


def _masked_mixed_formats(path):
    values = np.ma.array(
        [[1, 2], [0, 0], [3, 4]],
        mask=[[False, False], [True, True], [False, False]],
        dtype=np.int16,
    )
    wfdb.write_signals(
        path,
        values,
        fs=125,
        kind="digital",
        formats=["16", "212"],
        channel_names=["I", "II"],
        units=["mV", "mV"],
        adc_gain=[200.0, 200.0],
        baseline=[0, 0],
    )


def _expanded_mixed_spf(path):
    values = (
        np.ma.array([1, 2, 3, 4], mask=[0, 1, 0, 0], dtype=np.int16),
        np.ma.array([-1, -2], mask=[0, 1], dtype=np.int16),
    )
    wfdb.write_signals(
        path,
        values,
        fs=125,
        kind="digital",
        formats=["16", "212"],
        channel_names=["I", "II"],
        units=["mV", "mV"],
        samples_per_frame=[2, 1],
        adc_gain=[200.0, 200.0],
        baseline=[0, 0],
    )


def _calculated_calibration(path):
    values = np.array([[0.1, 0.2], [np.nan, -0.3], [0.4, 0.5]])
    wfdb.write_signals(
        path,
        values,
        fs=125,
        kind="physical",
        formats=["16", "24"],
        channel_names=["I", "II"],
        units=["mV", "mV"],
    )


def _record_inferred_format(path):
    record = wfdb.Record(
        record_name="source",
        n_sig=1,
        fs=125,
        sig_len=4,
        sig_name=["I"],
        units=["mV"],
        p_signal=np.array([[0.0], [0.125], [np.nan], [-0.25]]),
    )
    wfdb.write_record(path, record)


def _raw_skew(path):
    record = wfdb.Record(
        record_name="source",
        n_sig=2,
        fs=125,
        sig_len=4,
        sig_name=["I", "II"],
        units=["mV", "mV"],
        fmt=["16", "16"],
        adc_gain=[200.0, 200.0],
        baseline=[0, 0],
        skew=[0, 1],
        d_signal=np.array([[1, 10], [2, 20], [3, 30], [4, 40]], dtype=np.int16),
    )
    wfdb.write_record(path, record, signal_alignment="raw")


def _aligned_skew(path):
    read = wfdb.read_signals(
        "sample-data/100skew",
        kind="physical",
        layout="uniform",
        stop=20,
        channels=[1, 0],
    )
    read.write(path, signal_alignment="aligned")


def _flattened_multisegment(path):
    record = wfdb.read_record(
        "sample-data/multi-segment/041s/041s",
        kind="digital",
        layout="uniform",
        stop=8,
    )
    wfdb.write_record(path, record, signal_alignment="aligned")


def _variable_master(path):
    source = wfdb.rdheader("sample-data/multi-segment/p000878/p000878-2137-10-26-16-57")
    master = copy.copy(source)
    master.record_name = path.name
    master.wrheader(write_dir=str(path.parent))


def _archive(path):
    read = wfdb.read_signals(
        "sample-data/100", kind="digital", layout="uniform", stop=5
    )
    read.write(path.with_suffix(".wfdb"))


CASES = {
    "masked_mixed_formats": _masked_mixed_formats,
    "expanded_mixed_spf": _expanded_mixed_spf,
    "calculated_calibration": _calculated_calibration,
    "record_inferred_format": _record_inferred_format,
    "raw_skew": _raw_skew,
    "aligned_skew": _aligned_skew,
    "flattened_multisegment": _flattened_multisegment,
    "variable_master": _variable_master,
    "archive": _archive,
}


def _written_bytes(path, *, archive):
    """Capture complete files, or the members of a ZIP archive."""
    if archive:
        with zipfile.ZipFile(path.with_suffix(".wfdb")) as source:
            return {name: source.read(name) for name in source.namelist()}
    return {
        file.name: file.read_bytes() for file in path.parent.iterdir() if file.is_file()
    }


@pytest.mark.parametrize("case", CASES)
def test_writer_output_matches_5_17_0_bytes(tmp_path, case):
    """Each selected write retains its 5.17.0 header and signal bytes."""
    output = tmp_path / "output"
    output.mkdir()
    path = output / "copy"
    CASES[case](path)
    actual = _written_bytes(path, archive=case == "archive")
    expected_dir = FIXTURE_ROOT / case
    expected = {file.name: file.read_bytes() for file in expected_dir.iterdir()}
    assert actual.keys() == expected.keys()
    for name in expected:
        assert actual[name] == expected[name], f"{case}: {name} differs from 5.17.0"


def _generate_fixtures(cases):
    """Write fixtures once from the 5.17.0 release tree."""
    for case in cases:
        write = CASES[case]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "copy"
            write(path)
            files = _written_bytes(path, archive=case == "archive")
        fixture_dir = FIXTURE_ROOT / case
        if fixture_dir.exists():
            raise FileExistsError(f"fixture already exists: {fixture_dir}")
        fixture_dir.mkdir(parents=True)
        for name, content in files.items():
            (fixture_dir / name).write_bytes(content)


if __name__ == "__main__":
    if sys.argv[1:] == ["--generate"]:
        selected = CASES
    elif len(sys.argv) == 3 and sys.argv[1] == "--generate":
        selected = [sys.argv[2]]
    else:
        raise SystemExit(
            "usage: python tests/test_writer_byte_fixtures.py --generate [case]"
        )
    _generate_fixtures(selected)
