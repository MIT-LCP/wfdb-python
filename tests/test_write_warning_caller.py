"""Check that overwrite warnings identify the user's write call."""

import inspect
import warnings

import pytest

import wfdb
from tests._legacy_reader import read_mutable_record


@pytest.mark.parametrize(
    "writer",
    [
        "write_record",
        "record_write",
        "signal_read_write",
        "flattened_signal_read_write",
        "wrsamp",
    ],
)
def test_overwrite_warning_points_to_caller(tmp_path, writer):
    """Each write path reports the user's call site."""
    (tmp_path / "copy.dat").write_bytes(b"existing")
    if writer in ("signal_read_write", "flattened_signal_read_write"):
        path = (
            "sample-data/multi-segment/041s/041s"
            if writer == "flattened_signal_read_write"
            else "sample-data/100"
        )
        source = wfdb.read_record(path, stop=10, kind="digital", layout="uniform")
    else:
        source = read_mutable_record(
            "sample-data/100", stop=10, kind="digital", layout="uniform"
        )

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        if writer == "write_record":
            line = inspect.currentframe().f_lineno + 1
            wfdb.write_record(tmp_path / "copy", source)
        elif writer in (
            "record_write",
            "signal_read_write",
            "flattened_signal_read_write",
        ):
            line = inspect.currentframe().f_lineno + 1
            source.write(tmp_path / "copy")
        else:
            source.record_name = "copy"
            source.file_name = ["copy.dat"] * source.n_sig
            line = inspect.currentframe().f_lineno + 1
            source.wrsamp(write_dir=str(tmp_path))

    overwrite = [
        warning
        for warning in caught
        if "replaces existing signal files" in str(warning.message)
    ]
    assert len(overwrite) == 1
    assert overwrite[0].filename == __file__
    assert overwrite[0].lineno == line
