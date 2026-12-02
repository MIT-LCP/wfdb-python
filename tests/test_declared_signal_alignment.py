"""Replacement arrays can declare whether source skew has been applied."""

import numpy as np
import pytest

import wfdb


@pytest.mark.parametrize("writer", ["write", "wrsamp"])
def test_replacing_aligned_values_with_raw_values(tmp_path, writer):
    """The declaration preserves source skew and the aligned signal."""
    path = "sample-data/100skew"
    aligned = wfdb.read_record(path, start=649000, kind="digital")
    raw = wfdb.read_record(path, start=649000, kind="digital", ignore_skew=True)
    aligned.d_signal = raw.d_signal
    aligned.declare_signal_alignment("raw")

    if writer == "write":
        aligned.write(tmp_path / "copy")
        output = tmp_path / "copy"
    else:
        aligned.record_name = "copy"
        aligned.file_name = ["copy.dat"] * aligned.n_sig
        aligned.wrsamp(write_dir=str(tmp_path))
        output = tmp_path / "copy"

    written = wfdb.read_record(output, kind="digital")
    np.testing.assert_array_equal(
        written.d_signal, wfdb.read_record(path, start=649000, kind="digital").d_signal
    )
    assert wfdb.read_header(output).signals[1].skew == 3


def test_replacing_raw_values_with_aligned_values(tmp_path):
    """The declaration prevents applying source skew a second time."""
    path = "sample-data/100skew"
    raw = wfdb.read_record(path, start=649000, kind="digital", ignore_skew=True)
    aligned = wfdb.read_record(path, start=649000, kind="digital")
    raw.d_signal = aligned.d_signal
    raw.declare_signal_alignment("aligned")

    raw.write(tmp_path / "copy")

    written = wfdb.read_record(tmp_path / "copy", kind="digital")
    np.testing.assert_array_equal(written.d_signal, aligned.d_signal)
    assert wfdb.read_header(tmp_path / "copy").signals[1].skew in (None, 0)


def test_short_selection_declared_raw_still_rejects_missing_tail(tmp_path):
    """A declaration cannot invent samples beyond a selected view."""
    record = wfdb.read_record("sample-data/100skew", stop=100, kind="digital")
    record.declare_signal_alignment("raw")

    with pytest.raises(ValueError, match="extra tail samples"):
        record.write(tmp_path / "copy")
    assert not list(tmp_path.iterdir())


def test_alignment_declaration_requires_one_loaded_form():
    """One declaration cannot describe two potentially different arrays."""
    record = wfdb.read_record("sample-data/100skew", stop=100, kind="digital")
    record.p_signal = record.dac()

    with pytest.raises(ValueError, match="Exactly one signal form"):
        record.declare_signal_alignment("raw")
