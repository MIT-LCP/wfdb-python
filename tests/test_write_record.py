"""Tests for writing the current values of a single-segment Record."""

import fsspec
import numpy as np
import pytest

import wfdb


def test_digital_round_trip_renames_files_and_preserves_source(tmp_path):
    """A selected digital read writes under the destination stem."""
    source = wfdb.read_record("sample-data/100", stop=100, kind="digital")
    old_files = source.file_name.copy()
    old_checksum = source.checksum.copy()
    old_values = source.d_signal.copy()
    path = tmp_path / "copy"

    assert wfdb.write_record(path, source) is None

    result = wfdb.read_record(path, kind="digital")
    np.testing.assert_array_equal(result.d_signal, old_values)
    assert result.file_name == ["copy.dat", "copy.dat"]
    assert result.sig_name == source.sig_name
    assert result.fs == source.fs
    assert source.record_name == "100"
    assert source.file_name == old_files
    assert source.checksum == old_checksum
    np.testing.assert_array_equal(source.d_signal, old_values)


def test_physical_round_trip(tmp_path):
    """A physical read can be written and read within its quantization."""
    source = wfdb.read_record("sample-data/100", stop=100)
    path = tmp_path / "copy"
    wfdb.write_record(path, source)
    result = wfdb.read_record(path)
    np.testing.assert_allclose(
        result.p_signal,
        source.p_signal,
        atol=1 / min(source.adc_gain),
        rtol=0,
    )
    assert source.d_signal is None


def test_expanded_digital_round_trip_preserves_file_groups(tmp_path):
    """Expanded samples and multiple source signal files retain their grouping."""
    source = wfdb.read_record(
        "sample-data/mixedsignals", stop=10, kind="digital", layout="expanded"
    )
    path = tmp_path / "copy"
    wfdb.write_record(path, source)
    result = wfdb.read_record(path, kind="digital", layout="expanded")
    for actual, expected in zip(result.e_d_signal, source.e_d_signal):
        np.testing.assert_array_equal(actual, expected)
    assert result.file_name == [
        "copy_0.dat",
        "copy_0.dat",
        "copy_0.dat",
        "copy_1.dat",
        "copy_1.dat",
        "copy_2.dat",
    ]
    assert source.file_name[0] == "mixedsignals_e.dat"


def test_loaded_forms_need_an_unambiguous_selection(tmp_path):
    """The writer does not silently choose among loaded signal arrays."""
    source = wfdb.read_record("sample-data/100", stop=20, kind="digital")
    source.p_signal = source.dac() + 0.1
    path = tmp_path / "copy"
    with pytest.raises(ValueError, match="Multiple signal forms"):
        wfdb.write_record(path, source)

    wfdb.write_record(path, source, kind="digital")
    digital = wfdb.read_record(path, kind="digital").d_signal.copy()
    np.testing.assert_array_equal(digital, source.d_signal)

    wfdb.write_record(path, source, kind="physical")
    physical = wfdb.read_record(path, kind="digital").d_signal
    assert np.any(physical != digital)
    assert source.p_signal is not None
    np.testing.assert_array_equal(source.d_signal, digital)


def test_both_layouts_require_layout(tmp_path):
    """The requested kind alone cannot choose a loaded layout."""
    source = wfdb.read_record(
        "sample-data/mixedsignals", stop=10, kind="physical", layout="expanded"
    )
    source.p_signal = wfdb.read_record(
        "sample-data/mixedsignals", stop=10, kind="physical"
    ).p_signal
    with pytest.raises(ValueError, match="Multiple signal forms"):
        wfdb.write_record(tmp_path / "copy", source, kind="physical")


def test_flattened_selection_writes_current_view(tmp_path):
    """A combined multi-segment selection is written as one Record."""
    source = wfdb.read_record(
        "sample-data/multi-segment/041s/041s",
        start=900,
        stop=1100,
        kind="digital",
    )
    assert source.source_segments is not None
    path = tmp_path / "copy"
    wfdb.write_record(path, source)
    result = wfdb.read_record(path, kind="digital")
    assert type(result) is wfdb.Record
    np.testing.assert_array_equal(result.d_signal, source.d_signal)
    assert source.source_segments is not None


def test_local_archive_round_trip(tmp_path):
    """The output path may select a local WFDB archive."""
    source = wfdb.read_record("sample-data/100", stop=10, kind="digital")
    path = tmp_path / "copy.wfdb"
    wfdb.write_record(path, source)
    result = wfdb.read_record(path, kind="digital")
    np.testing.assert_array_equal(result.d_signal, source.d_signal)
    assert not (tmp_path / "copy.hea").exists()


@pytest.mark.parametrize("path", ["memory://write-record/copy", "memory://copy"])
def test_memory_uri_round_trip(path):
    """A cloud record stem uses the existing staged writer."""
    source = wfdb.read_record("sample-data/100", stop=10, kind="digital")
    memory = fsspec.filesystem("memory")
    try:
        wfdb.write_record(path, source)
        result = wfdb.read_record(path, kind="digital")
        np.testing.assert_array_equal(result.d_signal, source.d_signal)
    finally:
        for suffix in (".hea", ".dat"):
            if memory.exists(path + suffix):
                memory.rm(path + suffix)


def test_invalid_record_and_destinations(tmp_path):
    """Unsupported inputs fail before creating files."""
    source = wfdb.read_record("sample-data/100", stop=10, kind="digital")
    multi = wfdb.read_record(
        "sample-data/multi-segment/041s/041s", combine_segments=False, kind="digital"
    )
    with pytest.raises(TypeError, match="MultiRecord"):
        wfdb.write_record(tmp_path / "copy", multi)
    with pytest.raises(TypeError, match="record must be a Record"):
        wfdb.write_record(tmp_path / "copy", object())
    with pytest.raises(ValueError, match="record stem"):
        wfdb.write_record(tmp_path / "copy.hea", source)
    with pytest.raises(ValueError, match="physionet://"):
        wfdb.write_record("physionet://mitdb/1.0.0/copy", source)
    with pytest.raises(ValueError, match="cloud storage"):
        wfdb.write_record("memory://write-record/copy.wfdb", source)
    assert not (tmp_path / "copy.hea").exists()


def test_missing_or_mismatched_values(tmp_path):
    """A header-only record or a mismatched request has no values to write."""
    source = wfdb.read_record("sample-data/100", stop=10, kind="digital")
    with pytest.raises(ValueError, match="No loaded signal values"):
        wfdb.write_record(tmp_path / "copy", source, kind="physical")
    source.d_signal = None
    with pytest.raises(ValueError, match="No loaded signal values"):
        wfdb.write_record(tmp_path / "copy", source)
