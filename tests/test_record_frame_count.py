"""The readable frame count on Record and MultiRecord."""

import copy
import pickle

import numpy as np
import pytest

import wfdb
from tests._legacy_reader import read_mutable_record


@pytest.mark.parametrize("record_type", [wfdb.Record, wfdb.MultiRecord])
def test_frame_count_alias_shares_sig_len_storage(record_type):
    """The new name reads and writes the existing sig_len field."""
    record = record_type(n_frames=4)
    assert record.n_frames == record.sig_len == 4
    assert "n_frames" not in vars(record)

    record.n_frames = 3
    assert record.sig_len == 3
    record.sig_len = 2
    assert record.n_frames == 2
    record.n_frames = None
    assert record.sig_len is None
    assert record_type(n_frames=0).sig_len == 0


@pytest.mark.parametrize("record_type", [wfdb.Record, wfdb.MultiRecord])
def test_frame_count_constructor_rejects_both_spellings(record_type):
    """Two frame counts cannot be supplied to one constructor."""
    with pytest.raises(TypeError, match="both sig_len and n_frames"):
        record_type(sig_len=4, n_frames=5)


@pytest.mark.parametrize("record_type", [wfdb.Record, wfdb.MultiRecord])
@pytest.mark.parametrize(
    ("value", "error"),
    [
        ("4", TypeError),
        (4.5, TypeError),
        (True, TypeError),
        (np.bool_(True), TypeError),
        (-1, ValueError),
    ],
)
def test_new_frame_count_name_rejects_invalid_values(record_type, value, error):
    """The new spelling validates without changing legacy sig_len edits."""
    with pytest.raises(error, match="n_frames must be a non-negative integer"):
        record_type(n_frames=value)

    record = record_type(sig_len=4)
    with pytest.raises(error, match="n_frames must be a non-negative integer"):
        record.n_frames = value
    assert record.sig_len == 4
    record.sig_len = value
    assert record.n_frames == value


@pytest.mark.parametrize("record_type", [wfdb.Record, wfdb.MultiRecord])
def test_frame_count_accepts_numpy_integer_and_survives_copy(record_type):
    """The alias is a plain integer with no second serialized value."""
    original = record_type(n_frames=np.int64(4))
    assert type(original.sig_len) is int
    for record in (
        copy.copy(original),
        copy.deepcopy(original),
        pickle.loads(pickle.dumps(original)),
    ):
        assert record.n_frames == record.sig_len == 4
        assert "n_frames" not in vars(record)


def test_expanded_record_counts_base_frames_not_channel_samples():
    """A channel with two samples per frame has twice as many values."""
    record = read_mutable_record(
        "sample-data/test01_00s_frame", stop=4, layout="expanded"
    )

    assert record.n_frames == record.sig_len == record.metadata.n_frames == 4
    assert record.samps_per_frame == [1, 2, 1]
    assert [len(values) for values in record.e_p_signal] == [4, 8, 4]

    record.e_p_signal[1] = record.e_p_signal[1][:4]
    assert record.n_frames == record.metadata.n_frames == 4


def test_frame_count_on_header_only_and_segmented_reads():
    """The count describes the selected view, with or without samples."""
    header = wfdb.rdheader("sample-data/100")
    assert header.n_frames == header.sig_len == 650000
    assert header.p_signal is None

    path = "sample-data/multi-segment/041s/041s"
    multi = read_mutable_record(
        path, layout="uniform", start=900, stop=1100, combine_segments=False
    )
    combined = read_mutable_record(path, layout="uniform", start=900, stop=1100)
    assert multi.n_frames == combined.n_frames == 200
    assert multi.n_frames == sum(multi.seg_len)
    assert combined.metadata.n_frames == 200


def test_record_writer_uses_frame_count_alias(tmp_path):
    """An edited frame count cannot silently produce an inconsistent header."""
    record = read_mutable_record("sample-data/100", layout="uniform", stop=4)
    record.n_frames = 5

    with pytest.raises(ValueError):
        record.write(tmp_path / "copy")
    assert not (tmp_path / "copy.hea").exists()

    record.n_frames = 4
    record.write(tmp_path / "copy")
    assert wfdb.read_header(tmp_path / "copy").n_frames == 4


def test_expanded_writer_checks_each_channel_length(tmp_path):
    """A shortened high-frequency channel cannot hide behind the first one."""
    record = read_mutable_record(
        "sample-data/test01_00s_frame", stop=4, layout="expanded"
    )
    record.e_p_signal[1] = record.e_p_signal[1][:4]

    with pytest.raises(ValueError, match=r"e_p_signal\[1\] has 4 samples; expected 8"):
        record.write(tmp_path / "copy", layout="expanded")

    assert not (tmp_path / "copy.hea").exists()


def test_writer_infers_unset_frame_count_on_copy(tmp_path):
    """An absent declaration is filled from the selected values on output."""
    record = read_mutable_record("sample-data/100", layout="uniform", stop=4)
    record.n_frames = None

    record.write(tmp_path / "copy")

    assert wfdb.read_header(tmp_path / "copy").n_frames == 4
    assert record.n_frames is None


def test_multi_record_writer_uses_frame_count_alias(tmp_path):
    """The master frame count must match the total segment lengths."""
    record = read_mutable_record(
        "sample-data/multi-segment/041s/041s",
        layout="uniform",
        stop=10,
        combine_segments=False,
    )
    record.n_frames = 11

    with pytest.raises(ValueError, match="seg_len.*sig_len"):
        record.wrsamp(write_dir=str(tmp_path))
    assert not (tmp_path / f"{record.record_name}.hea").exists()
