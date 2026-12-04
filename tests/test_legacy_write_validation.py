"""Validation of the signal form selected by the legacy record writer."""

import numpy as np
import pytest

import wfdb
from tests._legacy_reader import read_mutable_record


@pytest.mark.parametrize(
    ("expanded", "kind", "field"),
    [
        (False, "physical", "p_signal"),
        (False, "digital", "d_signal"),
        (True, "physical", "e_p_signal"),
        (True, "digital", "e_d_signal"),
    ],
)
def test_wrsamp_rejects_sliced_signal_before_writing(tmp_path, expanded, kind, field):
    """A channel slice needs matching metadata even on the legacy path."""
    name = "sample-data/test01_00s_frame" if expanded else "sample-data/100"
    record = read_mutable_record(
        name, stop=4, kind=kind, layout="expanded" if expanded else "uniform"
    )
    values = getattr(record, field)
    setattr(record, field, values[:1] if expanded else values[:, :1])

    with pytest.raises(
        ValueError,
        match=rf"{field} channel count 1 disagrees with: n_sig={record.n_sig}",
    ):
        record.wrsamp(expanded=expanded, write_dir=str(tmp_path))

    assert not (tmp_path / f"{record.record_name}.hea").exists()
    if kind == "physical":
        assert getattr(record, "e_d_signal" if expanded else "d_signal") is None


def test_wrsamp_checks_only_the_selected_signal_form(tmp_path):
    """An unrelated physical array does not override loaded digital values."""
    record = read_mutable_record(
        "sample-data/100", layout="uniform", stop=4, kind="digital"
    )
    expected = record.d_signal.copy()
    record.p_signal = record.dac()[:, :1]

    record.wrsamp(write_dir=str(tmp_path))

    written = read_mutable_record(tmp_path / "100", layout="uniform", kind="digital")
    np.testing.assert_array_equal(written.d_signal, expected)


def test_wrsamp_checks_retained_channel_fields_but_recalculates_checksum(tmp_path):
    """Legacy writes retain byte offsets but replace outdated checksums."""
    record = read_mutable_record(
        "sample-data/100", layout="uniform", stop=4, kind="digital"
    )
    record.byte_offset = [0]
    record.checksum = [0]

    with pytest.raises(ValueError, match="byte_offset length 1"):
        record.wrsamp(write_dir=str(tmp_path))
    assert not (tmp_path / "100.hea").exists()

    record.byte_offset = [0, 0]
    record.wrsamp(write_dir=str(tmp_path))
    assert (tmp_path / "100.hea").exists()


def test_wrsamp_requires_n_sig_before_writing(tmp_path):
    """A hand-built record without a channel count gets a useful error."""
    record = wfdb.Record(
        record_name="x",
        fs=100,
        sig_name=["I"],
        p_signal=np.array([[0.0], [0.1]]),
    )

    with pytest.raises(ValueError, match="n_sig must be set before calling"):
        record.wrsamp(write_dir=str(tmp_path))

    assert not (tmp_path / "x.hea").exists()
