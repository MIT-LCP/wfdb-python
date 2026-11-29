"""Logical metadata snapshots of mutable records."""

import datetime
import pickle
from dataclasses import FrozenInstanceError

import numpy as np
import pytest

import wfdb


def test_selected_record_metadata_is_a_fresh_immutable_snapshot():
    """A snapshot describes the selected view and survives later edits."""
    record = wfdb.rdrecord("sample-data/100", sampfrom=2, sampto=6, channels=[1])
    metadata = record.metadata

    assert isinstance(metadata, wfdb.RecordMetadata)
    assert (metadata.record_name, metadata.n_frames, metadata.n_signals) == (
        "100",
        4,
        1,
    )
    assert wfdb.read_header("sample-data/100").n_frames == 650000
    assert (metadata.fs, metadata.value_kind, metadata.value_layout) == (
        360,
        "physical",
        "uniform",
    )
    assert metadata.signals == (wfdb.LogicalSignalMetadata("V5", "mV", 1, 200.0, 1024),)
    assert metadata.comments == tuple(record.comments)
    assert not hasattr(metadata.signals[0], "file_name")
    assert isinstance(hash(metadata), int)
    assert pickle.loads(pickle.dumps(metadata)) == metadata
    assert pickle.loads(pickle.dumps(record)).metadata == metadata
    with pytest.raises(FrozenInstanceError):
        metadata.n_frames = 5

    record.sig_name[0] = "changed"
    record.comments.append("new comment")
    record.sig_len = 5

    assert metadata.n_frames == 4
    assert metadata.signals[0].name == "V5"
    assert "new comment" not in metadata.comments
    assert record.metadata.n_frames == 5
    assert record.metadata.signals[0].name == "changed"
    assert record.metadata.comments[-1] == "new comment"


@pytest.mark.parametrize(
    ("physical", "smooth_frames", "value_kind", "layout"),
    [
        (True, True, "physical", "uniform"),
        (False, True, "digital", "uniform"),
        (True, False, "physical", "expanded"),
        (False, False, "digital", "expanded"),
    ],
)
def test_metadata_reports_loaded_signal_mode(
    physical, smooth_frames, value_kind, layout
):
    """Each supported loaded representation has an explicit mode."""
    record = wfdb.rdrecord(
        "sample-data/100",
        sampto=4,
        physical=physical,
        smooth_frames=smooth_frames,
    )

    assert record.metadata.value_kind == value_kind
    assert record.metadata.value_layout == layout


def test_metadata_of_flattened_variable_layout_record():
    """Missing cross-segment calibration is not invented for the view."""
    record = wfdb.rdrecord(
        "sample-data/multi-segment/p000878/p000878-2137-10-26-16-57",
        sampto=10,
    )
    metadata = record.metadata

    assert metadata.n_frames == 10
    assert metadata.n_signals == 4
    assert metadata.signals[0].name == "PLETH"
    assert metadata.signals[0].units is None
    assert metadata.signals[0].adc_gain is None
    assert metadata.signals[0].baseline is None


def test_samples_per_frame_describes_returned_layout():
    """A smoothed array has one value per frame despite a faster source."""
    path = "sample-data/multi-segment/041s/041s01"
    uniform = wfdb.rdrecord(path, sampto=8, smooth_frames=True)
    expanded = wfdb.rdrecord(path, sampto=8, smooth_frames=False)

    assert uniform.p_signal.shape == (8, 7)
    assert uniform.samps_per_frame[:3] == [4, 4, 4]
    assert [signal.samples_per_frame for signal in uniform.metadata.signals[:3]] == [
        1,
        1,
        1,
    ]
    assert [len(values) for values in expanded.e_p_signal[:3]] == [32, 32, 32]
    assert [signal.samples_per_frame for signal in expanded.metadata.signals[:3]] == [
        4,
        4,
        4,
    ]


def test_partial_record_metadata_preserves_unknown_fields():
    """An incomplete manually created Record has no invented channels."""
    record = wfdb.Record(record_name="manual", fs=250)
    metadata = record.metadata

    assert metadata.n_signals is None
    assert metadata.signals is None
    assert metadata.comments is None
    assert metadata.value_kind is None
    assert metadata.value_layout is None

    record.n_sig = 2
    record.sig_name = ["I", "II"]
    assert [signal.name for signal in record.metadata.signals] == ["I", "II"]
    assert all(signal.units is None for signal in record.metadata.signals)


def test_header_only_record_has_no_loaded_mode():
    """A legacy header-only Record still has a logical channel view."""
    metadata = wfdb.rdheader("sample-data/100").metadata

    assert metadata.n_frames == 650000
    assert metadata.n_signals == 2
    assert [signal.name for signal in metadata.signals] == ["MLII", "V5"]
    assert metadata.value_kind is None
    assert metadata.value_layout is None


def test_metadata_base_datetime_uses_current_fields():
    """The snapshot's date and time follow the mutable Record fields."""
    record = wfdb.Record(
        record_name="dated",
        n_sig=0,
        fs=100,
        base_datetime=datetime.datetime(2020, 2, 1, 12, 34),
    )
    metadata = record.metadata

    assert metadata.base_datetime == datetime.datetime(2020, 2, 1, 12, 34)
    record.base_date = datetime.date(2020, 2, 2)
    assert record.metadata.base_datetime == datetime.datetime(2020, 2, 2, 12, 34)
    assert metadata.base_datetime == datetime.datetime(2020, 2, 1, 12, 34)


def test_metadata_rejects_misaligned_signal_fields():
    """A channel snapshot cannot silently drop unmatched list entries."""
    record = wfdb.Record(n_sig=2, sig_name=["I"])

    with pytest.raises(ValueError, match="sig_name has 1 values; expected 2"):
        _ = record.metadata


def test_metadata_rejects_multiple_loaded_modes():
    """The snapshot does not guess which signal array is authoritative."""
    record = wfdb.Record(
        n_sig=1,
        p_signal=np.zeros((2, 1)),
        d_signal=np.zeros((2, 1), dtype=np.int16),
    )

    with pytest.raises(ValueError, match="multiple loaded signal fields"):
        _ = record.metadata
