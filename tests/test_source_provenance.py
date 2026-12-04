"""Public source-header and source-selection views for loaded records."""

import copy
import pickle
import shutil
from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

import wfdb
from tests._legacy_reader import read_mutable_record
from wfdb.io import record as record_module
from wfdb.io.archive import create_archive


def test_selected_record_exposes_original_header_and_source_coordinates():
    """A selected view retains the full source header and original indices."""
    path = "sample-data/100"
    loaded = read_mutable_record(path, layout="uniform", start=2, stop=6, channels=[1])

    assert loaded.source_header == wfdb.read_header(path)
    assert loaded.source_signal_header == loaded.source_header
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
    no_length = read_mutable_record(
        "sample-data/100-no-len", layout="uniform", start=2, stop=6
    )
    assert no_length.source_header.n_frames is None
    assert no_length.metadata.n_frames == 4

    skewed = read_mutable_record("sample-data/100skew", layout="uniform", stop=4)
    assert skewed.source_header.signals[1].skew == 3


def test_source_selection_preserves_channel_order():
    """Source indices follow the selected output channel order."""
    loaded = read_mutable_record(
        "sample-data/100", layout="uniform", stop=2, channels=[1, 0]
    )
    assert loaded.source_selection.channels == (1, 0)
    assert loaded.sig_name == ["V5", "MLII"]


@pytest.mark.parametrize("combine_segments", [True, False])
def test_multi_segment_source_coordinates(combine_segments):
    """Combined and preserved reads refer to the main source header."""
    path = "sample-data/multi-segment/041s/041s"
    loaded = read_mutable_record(
        path,
        layout="uniform",
        start=500,
        stop=1500,
        channels=[1],
        combine_segments=combine_segments,
    )

    assert loaded.source_header == wfdb.read_header(path)
    assert isinstance(loaded.source_header, wfdb.MultiSegmentHeader)
    assert loaded.source_selection == wfdb.SourceSelection(500, 1500, (1,))
    bundle = wfdb.read_multi_segment_headers(path)
    assert loaded.source_signal_header == bundle.signal_header
    assert loaded.source_signal_header.signals[1].name == "I"
    if combine_segments:
        assert isinstance(loaded, wfdb.Record)
        assert loaded.source_segments[0].start == 0
    else:
        assert isinstance(loaded, wfdb.MultiRecord)
        segment = next(part for part in loaded.segments if part is not None)
        assert isinstance(segment.source_header, wfdb.SingleSegmentHeader)
        assert segment.source_signal_header == segment.source_header
        assert segment.source_selection is not None


def test_variable_layout_source_signal_header():
    """A variable-layout selection refers to the original layout header."""
    path = "sample-data/multi-segment/p000878/p000878-2137-10-26-16-57"
    loaded = read_mutable_record(path, layout="uniform", stop=2, channels=[0])
    bundle = wfdb.read_multi_segment_headers(path)
    assert loaded.source_signal_header == bundle.signal_header
    assert loaded.source_signal_header.signals[0].name == "PLETH"


def test_multi_segment_archive_source_signal_header(tmp_path):
    """The channel-defining header is retained when reading an archive."""
    directory = Path("sample-data/multi-segment/041s")
    archive = tmp_path / "041s.wfdb"
    create_archive(list(directory.glob("*")), archive)
    loaded = read_mutable_record(archive, layout="uniform", stop=2, channels=[1])
    assert (
        loaded.source_signal_header
        == wfdb.read_multi_segment_headers(archive).signal_header
    )
    assert loaded.source_signal_header.signals[1].name == "I"


@pytest.mark.parametrize("combine_segments", [True, False])
def test_later_fixed_layout_selection_uses_loaded_segment(
    tmp_path, monkeypatch, combine_segments
):
    """A later selection never requests the first segment's header."""
    source = Path("sample-data/multi-segment/041s")
    for name in ("041s.hea", "041s02.hea", "041s02.dat"):
        shutil.copy(source / name, tmp_path / name)
    original_read = record_module._read_header_fields

    def read_header_fields(path, *args, **kwargs):
        if str(path).endswith("041s01"):
            raise PermissionError("unneeded first segment")
        return original_read(path, *args, **kwargs)

    monkeypatch.setattr(record_module, "_read_header_fields", read_header_fields)
    loaded = read_mutable_record(
        tmp_path / "041s",
        layout="uniform",
        start=1000,
        stop=1002,
        combine_segments=combine_segments,
    )
    assert loaded.source_header is not None
    assert loaded.source_signal_header == wfdb.read_header(source / "041s02")
    assert loaded.source_selection == wfdb.SourceSelection(1000, 1002, tuple(range(7)))


@pytest.mark.parametrize("record_type", [wfdb.Record, wfdb.MultiRecord])
def test_in_memory_records_have_no_source(record_type):
    """Constructed records have no file provenance."""
    loaded = record_type()
    assert loaded.source_header is None
    assert loaded.source_signal_header is None
    assert loaded.source_selection is None


def test_header_only_record_has_no_read_selection():
    """A metadata-only legacy read is not a signal read."""
    loaded = wfdb.rdheader("sample-data/100")
    assert loaded.source_header is None
    assert loaded.source_signal_header is None
    assert loaded.source_selection is None


def test_pickle_discards_read_time_provenance():
    """A restored record remains usable without a retained source."""
    loaded = read_mutable_record("sample-data/100", layout="uniform", stop=3)
    restored = pickle.loads(pickle.dumps(loaded))
    assert restored.source_header is None
    assert restored.source_signal_header is None
    assert restored.source_selection is None
    assert restored.metadata == loaded.metadata


@pytest.mark.parametrize("copy_function", [copy.copy, copy.deepcopy])
@pytest.mark.parametrize("combine_segments", [True, False])
def test_copy_retains_read_provenance(copy_function, combine_segments):
    """Copying a record keeps its immutable source views."""
    path = "sample-data/multi-segment/041s/041s"
    loaded = read_mutable_record(
        path, layout="uniform", stop=2, combine_segments=combine_segments
    )
    copied = copy_function(loaded)
    assert copied is not loaded
    assert copied.source_header == loaded.source_header
    assert copied.source_signal_header == loaded.source_signal_header
    assert copied.source_selection == loaded.source_selection


def test_signal_read_exposes_source_views_after_conversion():
    """The modern signal reader carries the same source coordinates."""
    loaded = wfdb.read_record("sample-data/100", layout="uniform", stop=3)
    assert loaded.source_header == wfdb.read_header("sample-data/100")
    assert loaded.source_signal_header == loaded.source_header
    assert loaded.source_selection == wfdb.SourceSelection(0, 3, (0, 1))
    converted = loaded.to_digital()
    assert converted.source_header == loaded.source_header
    assert converted.source_selection == loaded.source_selection
