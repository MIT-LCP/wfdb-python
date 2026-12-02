"""Replacement arrays can declare whether source skew has been applied."""

import pickle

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
    raw = wfdb.read_record(
        "sample-data/100skew", stop=100, kind="digital", ignore_skew=True
    )
    record.d_signal = raw.d_signal
    record.declare_signal_alignment("raw")

    with pytest.raises(ValueError, match="extra tail samples"):
        record.write(tmp_path / "copy")
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("ignore_skew", [False, True])
def test_raw_declaration_does_not_accept_changed_source_skew(tmp_path, ignore_skew):
    """The read's skew remains authoritative after a declaration."""
    path = "sample-data/100skew"
    record = wfdb.read_record(
        path, start=649000, kind="digital", ignore_skew=ignore_skew
    )
    raw = wfdb.read_record(path, start=649000, kind="digital", ignore_skew=True)
    record.d_signal = raw.d_signal
    record.skew = [0, 7]
    record.declare_signal_alignment("raw")

    with pytest.raises(ValueError, match="Cannot write new skew"):
        record.write(tmp_path / "copy")
    assert not list(tmp_path.iterdir())


def test_aligned_declaration_does_not_accept_changed_source_skew(tmp_path):
    """Switching to aligned values does not reset the original skew."""
    path = "sample-data/100skew"
    record = wfdb.read_record(path, start=649000, kind="digital", ignore_skew=True)
    aligned = wfdb.read_record(path, start=649000, kind="digital")
    record.d_signal = aligned.d_signal
    record.skew = [0, 7]
    record.declare_signal_alignment("aligned")

    with pytest.raises(ValueError, match="Cannot write new skew"):
        record.write(tmp_path / "copy")


@pytest.mark.parametrize("layout", ["uniform", "expanded"])
def test_raw_declaration_checks_replacement_frame_count(tmp_path, layout):
    """A short replacement remains unsafe even if the original read was full."""
    path = "sample-data/100skew"
    record = wfdb.read_record(path, start=649000, kind="digital", layout=layout)
    raw = wfdb.read_record(
        path,
        start=649000,
        stop=649500,
        kind="digital",
        layout=layout,
        ignore_skew=True,
    )
    if layout == "uniform":
        record.d_signal = raw.d_signal
    else:
        record.e_d_signal = raw.e_d_signal
    record.sig_len = 500
    record.declare_signal_alignment("raw")

    with pytest.raises(ValueError, match="extra tail samples"):
        record.write(tmp_path / "copy")
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("ignore_skew", [False, True])
def test_pickled_read_cannot_declare_raw_without_source_details(ignore_skew):
    """A pickle cannot silently drop the information needed for the tail check."""
    path = "sample-data/100skew"
    record = wfdb.read_record(path, stop=100, kind="digital", ignore_skew=ignore_skew)
    record = pickle.loads(pickle.dumps(record))
    raw = wfdb.read_record(path, stop=100, kind="digital", ignore_skew=True)
    record.d_signal = raw.d_signal

    with pytest.raises(ValueError, match="source read details were discarded"):
        record.declare_signal_alignment("raw")


def test_alignment_declaration_requires_one_loaded_form():
    """One declaration cannot describe two potentially different arrays."""
    record = wfdb.read_record("sample-data/100skew", stop=100, kind="digital")
    record.p_signal = record.dac()

    with pytest.raises(ValueError, match="Exactly one signal form"):
        record.declare_signal_alignment("raw")
