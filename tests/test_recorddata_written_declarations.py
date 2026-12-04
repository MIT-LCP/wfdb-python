"""Modern writes declare the samples actually encoded in their files."""

import hashlib

import numpy as np
import pytest

import wfdb


def _encoded_channels(path):
    """Read the written integer samples, including missing-value markers."""
    record = wfdb.rdrecord(str(path), physical=False)
    return record.d_signal.T


def test_derived_checksums_use_signed_wfdb_form(tmp_path):
    """An unedited full write retains the signed checksums of record 100."""
    read = wfdb.read_signals("sample-data/100", kind="digital", layout="uniform")
    destination = tmp_path / "copy"
    read.write(destination)
    header = wfdb.rdheader(str(destination))
    assert header.checksum == [-22131, 20052]


@pytest.mark.parametrize("kind", ["physical", "digital"])
@pytest.mark.parametrize("layout", ["uniform", "expanded"])
def test_full_skewed_multifrequency_write_uses_written_samples(tmp_path, kind, layout):
    """Initial values and checksums describe smoothed or aligned output."""
    read = wfdb.read_signals("sample-data/03700181", kind=kind, layout=layout)
    destination = tmp_path / "copy"
    read.write(destination, signal_alignment="aligned")
    header = wfdb.rdheader(str(destination))
    written = wfdb.rdrecord(
        str(destination), physical=False, smooth_frames=layout == "uniform"
    )
    channels = written.e_d_signal if layout == "expanded" else written.d_signal.T
    for index, samples in enumerate(channels):
        assert header.init_value[index] == int(samples[0])
        assert (header.checksum[index] - int(np.sum(samples))) % 65536 == 0
    if layout == "uniform":
        assert header.init_value == [56, -943, -208]
        assert [channel.init_value for channel in read.source_header.signals] == [
            67,
            -943,
            -304,
        ]
        if kind == "digital":
            # The data bytes match main before this declaration-only change.
            assert hashlib.sha256(
                destination.with_suffix(".dat").read_bytes()
            ).hexdigest() == (
                "89b9505bf76f1d1ea4b4f798a834867afbe7d53a0e5d355d632b47a321adf68e"
            )


@pytest.mark.parametrize("kind", ["physical", "digital"])
def test_explicit_source_formats_match_implicit_write(tmp_path, kind):
    """Repeating the source format cannot change modern write declarations."""
    read = wfdb.read_signals(
        "sample-data/03700181", kind=kind, layout="uniform", stop=40
    )
    implicit_dir = tmp_path / "implicit"
    explicit_dir = tmp_path / "explicit"
    implicit_dir.mkdir()
    explicit_dir.mkdir()
    read.write(implicit_dir / "copy", signal_alignment="aligned")
    wfdb.write_record(
        explicit_dir / "copy",
        read,
        signal_alignment="aligned",
        formats=["212", "212", "212"],
    )
    implicit = {file.name: file.read_bytes() for file in implicit_dir.iterdir()}
    explicit = {file.name: file.read_bytes() for file in explicit_dir.iterdir()}
    assert explicit == implicit


@pytest.mark.parametrize("kind", ["physical", "digital"])
@pytest.mark.parametrize("layout", ["uniform", "expanded"])
def test_selected_window_and_mask_declarations(tmp_path, kind, layout):
    """Windowed and masked reads declare their first encoded sample and sum."""
    read = wfdb.read_signals(
        "sample-data/test01_00s_frame",
        kind=kind,
        layout=layout,
        start=1,
        stop=8,
    )
    destination = tmp_path / "window"
    read.write(destination)
    header = wfdb.rdheader(str(destination))
    written = wfdb.rdrecord(
        str(destination), physical=False, smooth_frames=layout == "uniform"
    )
    channels = written.e_d_signal if layout == "expanded" else written.d_signal.T
    for index, samples in enumerate(channels):
        assert header.init_value[index] == int(samples[0])
        assert (header.checksum[index] - int(np.sum(samples))) % 65536 == 0


def test_header_without_adc_fields_still_writes(tmp_path):
    """Derived declarations can add their required ADC fields."""
    read = wfdb.read_signals(
        "sample-data/n8_evoked_raw_95_F1_R9",
        kind="physical",
        layout="uniform",
        stop=100,
    )
    destination = tmp_path / "n8"
    read.write(destination)
    header = wfdb.rdheader(str(destination))
    assert header.adc_res == [24, 24]
    assert header.adc_zero == [0, 0]
    channels = _encoded_channels(destination)
    assert header.init_value == [int(samples[0]) for samples in channels]


def test_full_n8_write_adds_derived_declarations(tmp_path):
    """A full read also gets truthful declarations without changing its data."""
    read = wfdb.read_signals(
        "sample-data/n8_evoked_raw_95_F1_R9", kind="digital", layout="uniform"
    )
    destination = tmp_path / "n8_full"
    read.write(destination)
    header = wfdb.rdheader(str(destination))
    channels = _encoded_channels(destination)
    assert header.adc_res == [24, 24]
    assert header.adc_zero == [0, 0]
    assert header.init_value == [int(samples[0]) for samples in channels]
    assert all(
        (declared - int(np.sum(samples))) % 65536 == 0
        for declared, samples in zip(header.checksum, channels, strict=True)
    )
