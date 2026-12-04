"""Readable per-channel samples-per-frame alias on Record."""

import copy
import pickle

import numpy as np
import pytest

import wfdb
from tests._legacy_reader import read_mutable_record


def test_samples_per_frame_constructor_and_alias_share_one_list():
    """The readable name does not create a second metadata list."""
    counts = [1, 2]
    record = wfdb.Record(n_signals=2, samples_per_frame=counts)
    assert record.samples_per_frame is record.samps_per_frame is counts
    assert "samples_per_frame" not in vars(record)

    record.samples_per_frame[1] = 3
    assert record.samps_per_frame == [1, 3]
    replacement = [2, 1]
    record.samps_per_frame = replacement
    assert record.samples_per_frame is replacement
    record.samples_per_frame = None
    assert record.samps_per_frame is None


def test_samples_per_frame_constructor_rejects_both_spellings():
    """Supplying both names does not silently choose one."""
    with pytest.raises(TypeError, match="both samps_per_frame and samples_per_frame"):
        wfdb.Record(samps_per_frame=[1], samples_per_frame=[2])


@pytest.mark.parametrize(
    ("value", "error"),
    [
        (2, TypeError),
        ((1, 2), TypeError),
        (["2"], TypeError),
        ([True], TypeError),
        ([np.bool_(True)], TypeError),
        ([0], ValueError),
        ([-1], ValueError),
    ],
)
def test_new_name_rejects_invalid_values(value, error):
    """The new spelling checks values without changing legacy assignments."""
    with pytest.raises(error, match="samples_per_frame"):
        wfdb.Record(samples_per_frame=value)

    record = wfdb.Record(samps_per_frame=[1])
    with pytest.raises(error, match="samples_per_frame"):
        record.samples_per_frame = value
    assert record.samps_per_frame == [1]
    record.samps_per_frame = value
    assert record.samples_per_frame == value


def test_samples_per_frame_alias_survives_copy_and_pickle():
    """Copies and serialized records retain one underlying list."""
    original = wfdb.Record(n_signals=2, samples_per_frame=[1, 2])
    for record in (
        copy.copy(original),
        copy.deepcopy(original),
        pickle.loads(pickle.dumps(original)),
    ):
        assert record.samples_per_frame is record.samps_per_frame
        assert record.samples_per_frame == [1, 2]
        assert "samples_per_frame" not in vars(record)


def test_selected_expanded_read_reports_per_channel_samples():
    """A selected channel keeps its samples-per-frame count."""
    path = "sample-data/test01_00s_frame"
    record = read_mutable_record(path, stop=4, channels=[1], layout="expanded")
    assert record.n_frames == 4
    assert record.samples_per_frame == [2]
    assert [len(values) for values in record.e_p_signal] == [8]
    assert wfdb.read_header(path).signals[1].samples_per_frame == 2


def test_samples_per_frame_alias_is_checked_when_writing(tmp_path):
    """A changed frame multiplier must agree with expanded values."""
    record = read_mutable_record(
        "sample-data/test01_00s_frame", stop=4, layout="expanded"
    )
    record.samples_per_frame = [1, 3, 1]

    with pytest.raises(ValueError, match="expected 12"):
        record.write(tmp_path / "copy", layout="expanded")
    assert not (tmp_path / "copy.hea").exists()

    record.samples_per_frame = [1, 2, 1]
    record.write(tmp_path / "copy", layout="expanded")
    header = wfdb.read_header(tmp_path / "copy")
    assert [signal.samples_per_frame for signal in header.signals] == [1, 2, 1]


def test_expanded_write_rejects_in_place_invalid_multiplier(tmp_path):
    """Editing the shared list cannot bypass write-time validation."""
    record = read_mutable_record(
        "sample-data/test01_00s_frame", stop=4, layout="expanded"
    )
    record.n_frames = None
    record.samples_per_frame[1] = 0

    with pytest.raises(
        ValueError, match=r"samples_per_frame\[1\] must be a positive integer"
    ):
        record.write(tmp_path / "copy", layout="expanded")

    assert not (tmp_path / "copy.hea").exists()


def test_uniform_read_retains_source_layout_but_uniform_write_uses_one(tmp_path):
    """The header field can differ from the loaded uniform array layout."""
    record = read_mutable_record(
        "sample-data/test01_00s_frame", layout="uniform", stop=4
    )
    assert record.samples_per_frame == [1, 2, 1]
    assert record.p_signal.shape == (4, 3)

    record.write(tmp_path / "copy")

    header = wfdb.read_header(tmp_path / "copy")
    assert [signal.samples_per_frame for signal in header.signals] == [1, 1, 1]
    assert record.samples_per_frame == [1, 2, 1]


def test_multi_record_has_no_top_level_samples_per_frame_alias():
    """Segment metadata remains on its segment records."""
    multi = read_mutable_record(
        "sample-data/multi-segment/041s/041s",
        layout="uniform",
        stop=10,
        combine_segments=False,
    )
    assert not hasattr(multi, "samples_per_frame")
    assert multi.segments[0].samples_per_frame is multi.segments[0].samps_per_frame
