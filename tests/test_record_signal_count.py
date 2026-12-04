"""Readable alias for a record's declared number of signal channels."""

import copy
import pickle

import numpy as np
import pytest

import wfdb
from tests._legacy_reader import read_mutable_record


@pytest.mark.parametrize("record_type", [wfdb.Record, wfdb.MultiRecord])
def test_constructor_and_mutable_count_alias_share_one_value(record_type):
    """Both spellings read and write the stored n_sig field."""
    record = record_type(n_signals=2)
    assert record.n_signals == record.n_sig == 2
    assert "n_signals" not in vars(record)

    record.n_signals = 3
    assert record.n_sig == 3
    record.n_sig = 1
    assert record.n_signals == 1
    record.n_signals = None
    assert record.n_sig is None
    assert record_type(n_signals=0).n_sig == 0


@pytest.mark.parametrize("record_type", [wfdb.Record, wfdb.MultiRecord])
def test_constructor_rejects_both_count_spellings(record_type):
    """Supplying two counts never silently chooses one."""
    with pytest.raises(TypeError, match="both n_sig and n_signals"):
        record_type(n_sig=2, n_signals=3)


@pytest.mark.parametrize("record_type", [wfdb.Record, wfdb.MultiRecord])
@pytest.mark.parametrize(
    ("value", "error"),
    [
        ("3", TypeError),
        (2.5, TypeError),
        (True, TypeError),
        (np.bool_(True), TypeError),
        (-1, ValueError),
    ],
)
def test_new_count_name_rejects_invalid_values(record_type, value, error):
    """The new spelling checks types without changing legacy n_sig writes."""
    with pytest.raises(error, match="n_signals must be a non-negative integer"):
        record_type(n_signals=value)

    record = record_type(n_sig=2)
    with pytest.raises(error, match="n_signals must be a non-negative integer"):
        record.n_signals = value
    assert record.n_sig == 2
    record.n_sig = value
    assert record.n_signals == value


@pytest.mark.parametrize("record_type", [wfdb.Record, wfdb.MultiRecord])
def test_new_count_name_accepts_integer_protocol(record_type):
    """NumPy integer scalars work through the new spelling."""
    record = record_type(n_signals=np.int64(2))
    assert record.n_sig == 2
    assert type(record.n_sig) is int


@pytest.mark.parametrize("record_type", [wfdb.Record, wfdb.MultiRecord])
def test_count_alias_survives_copy_and_pickle(record_type):
    """Copies and serialized records keep n_sig as the only count storage."""
    original = record_type(n_signals=2)
    for record in (
        copy.copy(original),
        copy.deepcopy(original),
        pickle.loads(pickle.dumps(original)),
    ):
        assert record.n_signals == record.n_sig == 2
        assert "n_signals" not in vars(record)


def test_count_alias_describes_declared_view_not_array_shape():
    """Loaded forms and array edits do not implicitly change the count."""
    record = read_mutable_record(
        "sample-data/100", layout="uniform", stop=4, kind="digital"
    )
    record.p_signal = record.dac()
    assert record.n_signals == record.metadata.n_signals == 2
    assert record.metadata.loaded_forms == ("physical_uniform", "digital_uniform")

    record.p_signal = record.p_signal[:, :1]
    assert record.n_signals == record.metadata.n_signals == 2
    record.n_signals = 1
    assert record.n_sig == record.metadata.n_signals == 1


def test_count_alias_on_header_only_and_segmented_records():
    """The count is available without loading any samples."""
    header = wfdb.rdheader("sample-data/100")
    assert header.n_signals == header.n_sig == 2
    assert header.metadata.n_signals == 2
    assert header.p_signal is None

    multi = wfdb.rdheader("sample-data/multi-segment/041s/041s")
    assert isinstance(multi, wfdb.MultiRecord)
    assert multi.n_signals == multi.n_sig
    assert (
        multi.n_signals
        == wfdb.read_header("sample-data/multi-segment/041s/041s").n_signals
    )


def test_writer_rejects_count_changed_through_alias(tmp_path):
    """The alias does not bypass write validation of loaded values."""
    record = read_mutable_record("sample-data/100", layout="uniform", stop=4)
    record.n_signals = 3

    with pytest.raises(ValueError, match="n_sig=3"):
        record.write(tmp_path / "copy")
    assert not (tmp_path / "copy.hea").exists()

    record.n_signals = 2
    record.write(tmp_path / "copy")
    assert wfdb.read_header(tmp_path / "copy").n_signals == 2


@pytest.mark.parametrize(
    ("path", "expected"),
    [
        ("sample-data/multi-segment/041s/041s", "fixed-layout segment"),
        (
            "sample-data/multi-segment/p000878/p000878-2137-10-26-16-57",
            "layout segment",
        ),
    ],
)
def test_multi_record_writer_rejects_master_count_mismatch(tmp_path, path, expected):
    """A master header cannot declare more channels than its layout defines."""
    record = read_mutable_record(
        path, layout="uniform", stop=10, combine_segments=False
    )
    record.n_signals += 1

    with pytest.raises(ValueError, match=expected) as error:
        record.wrsamp(write_dir=str(tmp_path))

    assert "n_sig (n_signals)" in str(error.value)
    assert not (tmp_path / f"{record.record_name}.hea").exists()
