"""Logical metadata snapshots of mutable records."""

import datetime
import inspect
import json
import pickle
from dataclasses import FrozenInstanceError, asdict

import numpy as np
import pytest

import wfdb
from tests._legacy_reader import read_mutable_record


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
    assert metadata.fs == 360
    assert metadata.loaded_forms == ("physical_uniform",)
    assert metadata.signals == (wfdb.LogicalSignalMetadata("V5", "mV", 200.0, 1024),)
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


def test_grouped_channel_metadata_tracks_current_fields_not_source():
    """A grouped snapshot follows edits while source provenance stays fixed."""
    record = read_mutable_record(
        "sample-data/100", layout="uniform", stop=4, channels=[1]
    )
    first = record.metadata

    assert len(first.channels) == 1
    assert first.channels[0].logical == first.signals[0]
    assert first.channels[0].storage.file_name == "100.dat"
    assert first.channels[0].storage.format == "212"
    assert record.source_header.signals[1].format == "212"
    assert pickle.loads(pickle.dumps(first)) == first
    assert isinstance(hash(first), int)

    record.fmt[0] = "16"
    record.sig_name[0] = "edited"

    assert first.channels[0].storage.format == "212"
    assert first.channels[0].logical.name == "V5"
    assert record.metadata.channels[0].storage.format == "16"
    assert record.metadata.channels[0].logical.name == "edited"
    assert record.source_header.signals[1].format == "212"
    with pytest.raises(FrozenInstanceError):
        first.channels[0].storage.format = "16"


def test_grouped_channels_are_unavailable_during_storage_list_edit():
    """A bad storage list does not erase usable logical metadata."""
    record = wfdb.Record(n_sig=2, sig_name=["I", "II"], fmt=["16"])

    assert [signal.name for signal in record.metadata.signals] == ["I", "II"]
    assert record.metadata.channels is None
    record.fmt.append("16")
    assert [channel.storage.format for channel in record.metadata.channels] == [
        "16",
        "16",
    ]


@pytest.mark.parametrize("alignment", ["aligned", "raw"])
def test_grouped_storage_omits_ambiguous_skew(alignment):
    """The source skew is not misrepresented as loaded-value alignment."""
    record = read_mutable_record(
        "sample-data/100skew", layout="uniform", stop=10, signal_alignment=alignment
    )

    assert record.source_header.signals[1].skew == 3
    assert record.skew[1] == 3
    assert not hasattr(record.metadata.channels[1].storage, "skew")


def test_grouped_storage_has_plain_integers_after_flattening():
    """Flattened channel fields remain serializable as annotated."""
    record = wfdb.rdrecord(
        "sample-data/multi-segment/041s/041s",
        sampto=4,
        m2s=True,
        physical=False,
    )
    storage = record.metadata.channels[0].storage

    assert type(storage.init_value) is int
    assert type(storage.samples_per_frame) is int
    json.dumps(asdict(storage))


def test_grouped_storage_frame_size_is_declaration_not_array_shape():
    """A uniform array can represent a higher-rate stored channel."""
    record = read_mutable_record(
        "sample-data/multi-segment/041s/041s01", stop=4, layout="uniform"
    )

    assert record.p_signal.shape == (4, record.n_sig)
    assert record.metadata.channels[0].storage.samples_per_frame == 4


@pytest.mark.parametrize(
    ("physical", "smooth_frames", "form"),
    [
        (True, True, "physical_uniform"),
        (False, True, "digital_uniform"),
        (True, False, "physical_expanded"),
        (False, False, "digital_expanded"),
    ],
)
def test_metadata_reports_loaded_signal_form(physical, smooth_frames, form):
    """Each supported loaded representation has an explicit form."""
    record = wfdb.rdrecord(
        "sample-data/100",
        sampto=4,
        physical=physical,
        smooth_frames=smooth_frames,
    )

    assert record.metadata.loaded_forms == (form,)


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


def test_loaded_forms_distinguish_uniform_and_expanded_arrays():
    """The form identifies the array layout without conflating frame counts."""
    path = "sample-data/multi-segment/041s/041s01"
    uniform = wfdb.rdrecord(path, sampto=8, smooth_frames=True)
    expanded = wfdb.rdrecord(path, sampto=8, smooth_frames=False)

    assert uniform.p_signal.shape == (8, 7)
    assert uniform.samps_per_frame[:3] == [4, 4, 4]
    assert uniform.metadata.loaded_forms == ("physical_uniform",)
    assert [len(values) for values in expanded.e_p_signal[:3]] == [32, 32, 32]
    assert expanded.metadata.loaded_forms == ("physical_expanded",)


def test_partial_record_metadata_preserves_unknown_fields():
    """An incomplete manually created Record has no invented channels."""
    record = wfdb.Record(record_name="manual", fs=250)
    metadata = record.metadata

    assert metadata.n_signals is None
    assert metadata.signals is None
    assert metadata.comments is None
    assert metadata.loaded_forms == ()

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
    assert metadata.loaded_forms == ()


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


def test_metadata_handles_misaligned_signal_fields_during_edits():
    """An incomplete channel group does not hide the rest of the snapshot."""
    record = wfdb.Record(n_sig=2, sig_name=["I"])

    assert record.metadata.n_signals == 2
    assert record.metadata.signals is None
    assert hasattr(record, "metadata")
    record.sig_name.append("II")
    assert [signal.name for signal in record.metadata.signals] == ["I", "II"]


@pytest.mark.parametrize("conversion", ["assignment", "set_features"])
@pytest.mark.parametrize("initial_form", ["physical", "digital"])
def test_metadata_reports_both_converted_arrays(initial_form, conversion):
    """Public conversions may leave physical and digital arrays together."""
    record = wfdb.rdrecord(
        "sample-data/100", sampto=4, physical=initial_form == "physical"
    )
    if initial_form == "physical":
        if conversion == "assignment":
            record.d_signal = record.adc()
        else:
            record.set_d_features(do_adc=True)
    elif conversion == "assignment":
        record.p_signal = record.dac()
    else:
        record.set_p_features(do_dac=True)

    assert record.metadata.loaded_forms == ("physical_uniform", "digital_uniform")
    assert hasattr(record, "metadata")
    assert getattr(record, "metadata", None) is not None
    assert dict(inspect.getmembers(record))["metadata"] == record.metadata


def test_metadata_counts_follow_record_attributes():
    """Manual array edits need corresponding updates to legacy count fields."""
    record = wfdb.Record(n_sig=2, sig_len=10, p_signal=np.zeros((10, 2)))
    record.p_signal = record.p_signal[:5, :1]

    assert (record.metadata.n_frames, record.metadata.n_signals) == (10, 2)


def test_metadata_lists_uniform_and_expanded_forms_together():
    """Each loaded array is reported without choosing a primary layout."""
    record = wfdb.Record(
        n_sig=1,
        sig_len=2,
        p_signal=np.zeros((2, 1)),
        e_d_signal=[np.zeros(4, dtype=np.int16)],
    )

    assert record.metadata.loaded_forms == (
        "physical_uniform",
        "digital_expanded",
    )


def test_metadata_handles_invalid_channel_count():
    """A noninteger channel count cannot be expanded into channel entries."""
    record = wfdb.Record(n_sig=2.0, sig_name=["I", "II"])

    assert record.metadata.n_signals is None
    assert record.metadata.signals is None
    assert hasattr(record, "metadata")


def test_metadata_handles_scalar_channel_field():
    """A scalar channel field leaves the channel group incomplete."""
    record = wfdb.Record(n_sig=1, sig_name=["I"], adc_gain=200.0)

    assert record.metadata.n_signals == 1
    assert record.metadata.signals is None


def test_metadata_rejects_string_channel_field():
    """A string cannot stand in for a per-channel name list."""
    record = wfdb.Record(n_sig=2, sig_name="II")

    assert record.metadata.n_signals == 2
    assert record.metadata.signals is None


def test_metadata_preserves_single_string_comment():
    """A manually supplied comment string remains one comment."""
    record = wfdb.Record(comments="made by hand")

    assert record.metadata.comments == ("made by hand",)
