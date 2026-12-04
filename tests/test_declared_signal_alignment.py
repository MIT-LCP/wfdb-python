"""A write can declare whether replacement values have source skew applied."""

import pickle

import numpy as np
import pytest

import wfdb
from tests._legacy_reader import read_mutable_record


@pytest.mark.parametrize("writer", ["write", "write_record"])
def test_replacing_aligned_values_with_raw_values(tmp_path, writer):
    """The declaration preserves source skew and the aligned signal."""
    path = "sample-data/100skew"
    aligned = read_mutable_record(path, layout="uniform", start=649000, kind="digital")
    raw = read_mutable_record(
        path, layout="uniform", start=649000, kind="digital", signal_alignment="raw"
    )
    aligned.d_signal = raw.d_signal
    previous = (aligned._applied_skew, aligned._read_skew)

    if writer == "write":
        aligned.write(tmp_path / "copy", signal_alignment="raw")
    else:
        wfdb.write_record(tmp_path / "copy", aligned, signal_alignment="raw")
    output = tmp_path / "copy"

    assert (aligned._applied_skew, aligned._read_skew) == previous

    written = read_mutable_record(output, layout="uniform", kind="digital")
    np.testing.assert_array_equal(
        written.d_signal,
        read_mutable_record(
            path, layout="uniform", start=649000, kind="digital"
        ).d_signal,
    )
    assert wfdb.read_header(output).signals[1].skew == 3


def test_replacing_raw_values_with_aligned_values(tmp_path):
    """The declaration prevents applying source skew a second time."""
    path = "sample-data/100skew"
    raw = read_mutable_record(
        path, layout="uniform", start=649000, kind="digital", signal_alignment="raw"
    )
    aligned = read_mutable_record(path, layout="uniform", start=649000, kind="digital")
    raw.d_signal = aligned.d_signal
    raw.write(tmp_path / "copy", signal_alignment="aligned")

    written = read_mutable_record(tmp_path / "copy", layout="uniform", kind="digital")
    np.testing.assert_array_equal(written.d_signal, aligned.d_signal)
    assert wfdb.read_header(tmp_path / "copy").signals[1].skew in (None, 0)


def test_short_selection_declared_raw_still_rejects_missing_tail(tmp_path):
    """A declaration cannot invent samples beyond a selected view."""
    record = read_mutable_record(
        "sample-data/100skew", layout="uniform", stop=100, kind="digital"
    )
    raw = read_mutable_record(
        "sample-data/100skew",
        layout="uniform",
        stop=100,
        kind="digital",
        signal_alignment="raw",
    )
    record.d_signal = raw.d_signal
    with pytest.raises(ValueError, match="Cannot write raw signal values"):
        record.write(tmp_path / "copy", signal_alignment="raw")
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("alignment", ["aligned", "raw"])
def test_raw_declaration_does_not_accept_changed_source_skew(tmp_path, alignment):
    """The read's skew remains authoritative after a declaration."""
    path = "sample-data/100skew"
    record = read_mutable_record(
        path, layout="uniform", start=649000, kind="digital", signal_alignment=alignment
    )
    raw = read_mutable_record(
        path, layout="uniform", start=649000, kind="digital", signal_alignment="raw"
    )
    record.d_signal = raw.d_signal
    record.skew = [0, 7]
    with pytest.raises(ValueError, match="skew that differs from the source read"):
        record.write(tmp_path / "copy", signal_alignment="raw")
    assert not list(tmp_path.iterdir())


def test_aligned_declaration_does_not_accept_changed_source_skew(tmp_path):
    """Switching to aligned values does not reset the original skew."""
    path = "sample-data/100skew"
    record = read_mutable_record(
        path, layout="uniform", start=649000, kind="digital", signal_alignment="raw"
    )
    aligned = read_mutable_record(path, layout="uniform", start=649000, kind="digital")
    record.d_signal = aligned.d_signal
    record.skew = [0, 7]
    with pytest.raises(ValueError, match="Cannot write new skew"):
        record.write(tmp_path / "copy", signal_alignment="aligned")


@pytest.mark.parametrize("layout", ["uniform", "expanded"])
def test_raw_declaration_checks_replacement_frame_count(tmp_path, layout):
    """A short replacement remains unsafe even if the original read was full."""
    path = "sample-data/100skew"
    record = read_mutable_record(path, start=649000, kind="digital", layout=layout)
    raw = read_mutable_record(
        path,
        start=649000,
        stop=649500,
        kind="digital",
        layout=layout,
        signal_alignment="raw",
    )
    if layout == "uniform":
        record.d_signal = raw.d_signal
    else:
        record.e_d_signal = raw.e_d_signal
    record.sig_len = 500
    with pytest.raises(ValueError, match="extra tail samples"):
        record.write(tmp_path / "copy", signal_alignment="raw")
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("alignment", ["aligned", "raw"])
def test_pickled_read_cannot_write_raw_without_source_details(tmp_path, alignment):
    """A pickle cannot silently drop the information needed for the tail check."""
    path = "sample-data/100skew"
    record = read_mutable_record(
        path, layout="uniform", stop=100, kind="digital", signal_alignment=alignment
    )
    record = pickle.loads(pickle.dumps(record))
    raw = read_mutable_record(
        path, layout="uniform", stop=100, kind="digital", signal_alignment="raw"
    )
    record.d_signal = raw.d_signal

    with pytest.raises(ValueError, match="source read details were discarded"):
        record.write(tmp_path / "copy", signal_alignment="raw")
    assert not list(tmp_path.iterdir())


def test_write_alignment_option_selects_one_of_multiple_loaded_forms(tmp_path):
    """The option applies to the chosen array for this write only."""
    path = "sample-data/100skew"
    record = read_mutable_record(path, layout="uniform", start=649000, kind="digital")
    record.p_signal = record.dac()
    raw = read_mutable_record(
        path, layout="uniform", start=649000, kind="digital", signal_alignment="raw"
    )
    record.d_signal = raw.d_signal

    record.write(tmp_path / "copy", kind="digital", signal_alignment="raw")

    written = read_mutable_record(tmp_path / "copy", layout="uniform", kind="digital")
    expected = read_mutable_record(path, layout="uniform", start=649000, kind="digital")
    np.testing.assert_array_equal(written.d_signal, expected.d_signal)


def test_write_alignment_option_does_not_outlive_a_write(tmp_path):
    """A later write needs its own alignment declaration."""
    path = "sample-data/100skew"
    record = read_mutable_record(path, layout="uniform", start=649000, kind="digital")
    raw = read_mutable_record(
        path, layout="uniform", start=649000, kind="digital", signal_alignment="raw"
    )
    record.d_signal = raw.d_signal
    record.write(tmp_path / "raw", signal_alignment="raw")

    record.d_signal = read_mutable_record(
        path, layout="uniform", start=649000, kind="digital"
    ).d_signal
    record.write(tmp_path / "aligned", signal_alignment="aligned")

    assert wfdb.read_header(tmp_path / "raw").signals[1].skew == 3
    assert wfdb.read_header(tmp_path / "aligned").signals[1].skew in (None, 0)


@pytest.mark.parametrize("alignment", ["aligned", "raw"])
def test_alignment_option_is_harmless_without_skew(tmp_path, alignment):
    """Batch writers need not special-case records with no skew."""
    record = read_mutable_record(
        "sample-data/100", layout="uniform", stop=8, kind="digital"
    )

    record.write(tmp_path / "copy", signal_alignment=alignment)

    written = read_mutable_record(tmp_path / "copy", layout="uniform", kind="digital")
    np.testing.assert_array_equal(written.d_signal, record.d_signal)


def test_invalid_alignment_option_rejected_without_skew(tmp_path):
    """A no-skew record still validates the new option's value."""
    record = read_mutable_record(
        "sample-data/100", layout="uniform", stop=8, kind="digital"
    )

    with pytest.raises(ValueError, match="alignment must be"):
        record.write(tmp_path / "copy", signal_alignment="shifted")
    assert not list(tmp_path.iterdir())
