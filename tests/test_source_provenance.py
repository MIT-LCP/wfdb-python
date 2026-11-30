"""Public source-header and source-selection views for loaded records."""

import pickle
from dataclasses import FrozenInstanceError

import pytest

import wfdb


def test_selected_record_exposes_original_header_and_source_coordinates():
    """A selected view retains the full source header and original indices."""
    path = "sample-data/100"
    loaded = wfdb.read_record(path, start=2, stop=6, channels=[1])

    assert loaded.source_header == wfdb.read_header(path)
    assert isinstance(loaded.source_header, wfdb.SingleSegmentHeader)
    assert loaded.source_selection == wfdb.SourceSelection(2, 6, (1,))
    assert loaded.source_header.n_frames == 650000
    assert loaded.metadata.n_frames == 4
    assert [signal.name for signal in loaded.source_header.signals] == ["MLII", "V5"]
    assert [signal.name for signal in loaded.metadata.signals] == ["V5"]

    source = loaded.source_header
    loaded.sig_name[0] = "edited"
    loaded.sig_len = 3
    assert loaded.source_header == source
    with pytest.raises(FrozenInstanceError):
        loaded.source_selection.start = 0


def test_source_header_preserves_omitted_length_and_stored_skew():
    """The source describes header values before inference and alignment."""
    no_length = wfdb.read_record("sample-data/100-no-len", start=2, stop=6)
    assert no_length.source_header.n_frames is None
    assert no_length.metadata.n_frames == 4

    skewed = wfdb.read_record("sample-data/100skew", stop=4)
    assert skewed.source_header.signals[1].skew == 3


def test_source_selection_preserves_channel_order():
    """Source indices follow the selected output channel order."""
    loaded = wfdb.read_record("sample-data/100", stop=2, channels=[1, 0])
    assert loaded.source_selection.channels == (1, 0)
    assert loaded.sig_name == ["V5", "MLII"]


@pytest.mark.parametrize("combine_segments", [True, False])
def test_multi_segment_source_coordinates(combine_segments):
    """Combined and preserved reads refer to the main source header."""
    path = "sample-data/multi-segment/041s/041s"
    loaded = wfdb.read_record(
        path, start=500, stop=1500, channels=[1], combine_segments=combine_segments
    )

    assert loaded.source_header == wfdb.read_header(path)
    assert isinstance(loaded.source_header, wfdb.MultiSegmentHeader)
    assert loaded.source_selection == wfdb.SourceSelection(500, 1500, (1,))
    if combine_segments:
        assert isinstance(loaded, wfdb.Record)
        assert loaded.source_segments[0].start == 0
    else:
        assert isinstance(loaded, wfdb.MultiRecord)
        segment = next(part for part in loaded.segments if part is not None)
        assert isinstance(segment.source_header, wfdb.SingleSegmentHeader)
        assert segment.source_selection is not None


@pytest.mark.parametrize("record_type", [wfdb.Record, wfdb.MultiRecord])
def test_in_memory_records_have_no_source(record_type):
    """Constructed records have no file provenance."""
    loaded = record_type()
    assert loaded.source_header is None
    assert loaded.source_selection is None


def test_header_only_record_has_no_read_selection():
    """A metadata-only legacy read is not a signal read."""
    loaded = wfdb.rdheader("sample-data/100")
    assert loaded.source_header is None
    assert loaded.source_selection is None


def test_pickle_discards_read_time_provenance():
    """A restored record remains usable without a retained source."""
    loaded = wfdb.read_record("sample-data/100", stop=3)
    restored = pickle.loads(pickle.dumps(loaded))
    assert restored.source_header is None
    assert restored.source_selection is None
    assert restored.metadata == loaded.metadata
