"""Round trips from a selected signal view to a destination record."""

import numpy as np
import pytest

import wfdb


def test_write_selected_digital_view_under_new_name(tmp_path):
    """Writing preserves selected samples and logical channel metadata."""
    read = wfdb.read_signals(
        "sample-data/100",
        layout="uniform",
        kind="digital",
        start=10,
        stop=20,
        channels=[1],
    )
    original_name = read.metadata.record_name
    original_files = read.to_legacy_record().file_name
    destination = tmp_path / "selected"
    read.write(destination)

    written = wfdb.read_signals(destination, layout="uniform", kind="digital")
    np.testing.assert_array_equal(written.signals.values, read.signals.values)
    assert written.metadata.n_frames == 10
    assert written.metadata.n_signals == 1
    assert written.metadata.fs == read.metadata.fs
    assert written.metadata.signals == read.metadata.signals
    assert written.metadata.comments == read.metadata.comments
    assert written.metadata.record_name == "selected"
    assert read.metadata.record_name == original_name
    assert read.to_legacy_record().file_name == original_files


def test_write_edited_physical_values_with_encoding_precision(tmp_path):
    """A physical edit is encoded from the current values, within one step."""
    read = wfdb.read_signals(
        "sample-data/100", layout="uniform", kind="physical", stop=4
    )
    read.signals.values[0, 0] = 0.123
    destination = tmp_path / "edited"
    read.write(destination)

    written = wfdb.read_signals(destination, layout="uniform", kind="physical")
    tolerance = 0.5 / read.metadata.signals[0].adc_gain + 1e-8
    np.testing.assert_allclose(
        written.signals.values[0, 0], read.signals.values[0, 0], atol=tolerance
    )


def test_write_expanded_multifrequency_view(tmp_path):
    """The destination keeps every sample and each signal file group."""
    read = wfdb.read_signals(
        "sample-data/mixedsignals", layout="expanded", kind="digital", stop=8
    )
    destination = tmp_path / "expanded"
    read.write(destination)

    written = wfdb.read_signals(destination, layout="expanded", kind="digital")
    assert written.signals.samples_per_frame == read.signals.samples_per_frame
    for actual, expected in zip(written.signals.values, read.signals.values):
        np.testing.assert_array_equal(actual, expected)
    file_names = wfdb.rdheader(str(destination)).file_name
    assert all(file.startswith("expanded") for file in file_names)
    assert len(set(file_names)) == 3


def test_write_archive_under_new_name(tmp_path):
    """A local archive contains the selected view under its destination name."""
    read = wfdb.read_signals(
        "sample-data/100", layout="uniform", kind="digital", stop=12
    )
    destination = tmp_path / "copy.wfdb"
    read.write(destination)

    written = wfdb.read_signals(destination, layout="uniform", kind="digital")
    np.testing.assert_array_equal(written.signals.values, read.signals.values)
    assert written.metadata.record_name == "copy"
    assert read.metadata.record_name == "100"


@pytest.mark.parametrize("alignment", ["aligned", "raw"])
def test_write_skew_view_without_changing_alignment(tmp_path, alignment):
    """A short aligned view writes; a short raw skewed view cannot."""
    read = wfdb.read_signals(
        "sample-data/100skew",
        layout="expanded",
        kind="digital",
        stop=50,
        signal_alignment=alignment,
    )
    destination = tmp_path / "aligned"
    if alignment == "raw":
        with pytest.raises(ValueError, match="extra tail samples"):
            read.write(destination, signal_alignment="raw")
        assert not list(tmp_path.iterdir())
        return
    read.write(destination, signal_alignment="aligned")

    written = wfdb.read_signals(
        destination,
        layout="expanded",
        kind="digital",
        signal_alignment=alignment,
    )
    for actual, expected in zip(written.signals.values, read.signals.values):
        np.testing.assert_array_equal(actual, expected)
    header = wfdb.rdheader(str(destination))
    assert not any(header.skew)
    assert any(read.to_legacy_record().skew)


def test_write_full_raw_skew_view(tmp_path):
    """A full raw read retains the source skew when written."""
    read = wfdb.read_signals(
        "sample-data/100skew",
        layout="expanded",
        kind="digital",
        signal_alignment="raw",
    )
    destination = tmp_path / "copy"

    read.write(destination, signal_alignment="raw")

    written = wfdb.read_signals(
        destination, layout="expanded", kind="digital", signal_alignment="raw"
    )
    for actual, expected in zip(written.signals.values, read.signals.values):
        np.testing.assert_array_equal(actual, expected)
    assert wfdb.read_header(destination).signals[1].skew == 3


def test_write_flattened_multisegment_view(tmp_path):
    """The logical values survive writing as one destination record."""
    read = wfdb.read_signals(
        "sample-data/multi-segment/041s/041s",
        layout="expanded",
        kind="physical",
        stop=200,
    )
    destination = tmp_path / "flat"
    read.write(destination)

    written = wfdb.read_signals(destination, layout="expanded", kind="physical")
    assert written.metadata.n_frames == read.metadata.n_frames
    assert written.metadata.n_signals == read.metadata.n_signals
    assert written.metadata.base_datetime == read.metadata.base_datetime
    assert written.source_segments == ()
    for actual, expected in zip(written.signals.values, read.signals.values):
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-6)
    assert read.source_segments


def test_write_memory_cloud_view(tmp_path):
    """A writable fsspec URI works without changing the source result."""
    read = wfdb.read_signals(
        "sample-data/100", layout="uniform", kind="digital", stop=8
    )
    destination = f"memory://wfdb-roundtrip/{tmp_path.name}/cloud"
    read.write(destination)

    written = wfdb.read_signals(destination, layout="uniform", kind="digital")
    np.testing.assert_array_equal(written.signals.values, read.signals.values)


def test_write_drops_source_file_byte_offset(tmp_path):
    """A renamed record does not retain padding from a source .mat file."""
    read = wfdb.read_signals(
        "sample-data/a103l",
        layout="uniform",
        kind="digital",
        start=5,
        stop=405,
    )
    assert read.to_legacy_record().byte_offset == [24] * 3
    destination = tmp_path / "without_offset"
    read.write(destination)

    written = wfdb.read_signals(destination, layout="uniform", kind="digital")
    np.testing.assert_array_equal(written.signals.values, read.signals.values)
    assert wfdb.rdheader(str(destination)).byte_offset == [None] * 3
    assert read.to_legacy_record().byte_offset == [24] * 3


@pytest.mark.parametrize("path", ["", "out.hea", "out.dat", "memory://out.wfdb"])
def test_write_rejects_ambiguous_or_unsupported_paths(path):
    """Invalid destinations fail before writing any files."""
    read = wfdb.read_signals(
        "sample-data/100", layout="uniform", kind="digital", stop=2
    )
    with pytest.raises(ValueError, match="path|cloud storage"):
        read.write(path)


@pytest.mark.parametrize("name", ["x.v1", "my rec"])
def test_write_rejects_record_names_that_cannot_be_read_back(tmp_path, name):
    """The destination name must satisfy the WFDB header grammar."""
    read = wfdb.read_signals(
        "sample-data/100", layout="uniform", kind="digital", stop=2
    )
    with pytest.raises(ValueError, match="record_name must only comprise"):
        read.write(tmp_path / name)


@pytest.mark.parametrize(
    ("record_name", "file_name", "message"),
    [
        ("bad.name", "valid.dat", "record_name must only comprise"),
        ("valid", "bad name.dat", "File names should only contain"),
    ],
)
def test_legacy_writer_rejects_invalid_names(tmp_path, record_name, file_name, message):
    """Record.wrsamp validates the entire record and signal file names."""
    record = wfdb.rdrecord("sample-data/100", physical=False, sampto=2)
    record.record_name = record_name
    record.file_name = [file_name] * record.n_sig
    with pytest.raises(ValueError, match=message):
        record.wrsamp(write_dir=str(tmp_path))


@pytest.mark.parametrize(
    ("source", "kind"),
    [
        ("sample-data/310derive", "digital"),
        ("sample-data/binformats", "digital"),
        ("sample-data/binformats", "physical"),
    ],
)
def test_write_reports_unsupported_signal_format(tmp_path, source, kind):
    """Unsupported encodings fail before conversion or writing files."""
    read = wfdb.read_signals(source, layout="uniform", kind=kind, stop=10)
    with pytest.raises(ValueError, match="following formats: .*212.*unsupported:.*310"):
        read.write(tmp_path / "unsupported")
    assert not any(tmp_path.iterdir())


@pytest.mark.parametrize("physical", [False, True])
def test_legacy_write_rejects_unsupported_formats_before_conversion(tmp_path, physical):
    """Record.wrsamp reports formats consistently for both signal kinds."""
    record = wfdb.rdrecord("sample-data/binformats", physical=physical, sampto=10)
    record.record_name = "unsupported"
    record.file_name = [f"unsupported_{i}.dat" for i in range(record.n_sig)]
    with pytest.raises(ValueError, match="following formats: .*212.*unsupported:.*310"):
        record.wrsamp(write_dir=str(tmp_path))
    assert not any(tmp_path.iterdir())


def test_legacy_write_reports_invalid_numeric_format(tmp_path):
    """An invalid numeric format gets a useful error rather than a TypeError."""
    record = wfdb.rdrecord("sample-data/100", physical=False, sampto=10)
    record.fmt = [16, "212"]
    with pytest.raises(ValueError, match="following formats: .*212.*unsupported: 16"):
        record.wrsamp(write_dir=str(tmp_path))
    assert not any(tmp_path.iterdir())
