"""Missing samples in a format with no reserved digital marker."""

import shutil

import numpy as np
import pytest

import wfdb
from tests._legacy_reader import read_mutable_record


def _format8_gap(tmp_path, gap_first):
    """Build a fixed-layout record from the sample format 8 data and a gap."""
    shutil.copy("sample-data/binformats.d0", tmp_path / "part.dat")
    (tmp_path / "part.hea").write_text(
        "part 1 200 8\npart.dat 8 200/mV 12 0 -2047 -31143 0 I\n"
    )
    lines = ["~ 4", "part 8"] if gap_first else ["part 8", "~ 4"]
    (tmp_path / "multi.hea").write_text("multi/2 1 200 12\n" + "\n".join(lines) + "\n")
    return tmp_path / "multi"


def _channel_values(read, layout):
    return read.signals.values[:, 0] if layout == "uniform" else read.signals.values[0]


@pytest.mark.parametrize("gap_first", [True, False])
@pytest.mark.parametrize("layout", ["uniform", "expanded"])
def test_format8_gap_is_masked_and_converts(tmp_path, gap_first, layout):
    """Modern arrays carry gaps without inventing a format 8 marker."""
    path = _format8_gap(tmp_path, gap_first)
    digital = wfdb.read_record(path, kind="digital", layout=layout)
    values = _channel_values(digital, layout)
    original_data = np.asarray(values).copy()
    expected_mask = [True] * 4 + [False] * 8 if gap_first else [False] * 8 + [True] * 4
    np.testing.assert_array_equal(np.ma.getmaskarray(values), expected_mask)
    assert values.dtype.kind == "i"

    physical = digital.to_physical()
    np.testing.assert_array_equal(
        np.isnan(_channel_values(physical, layout)), expected_mask
    )
    direct_physical = wfdb.read_record(path, kind="physical", layout=layout)
    original_physical = np.asarray(_channel_values(direct_physical, layout)).copy()
    np.testing.assert_array_equal(
        np.isnan(_channel_values(direct_physical, layout)), expected_mask
    )
    restored = direct_physical.to_digital()
    np.testing.assert_array_equal(
        np.asarray(_channel_values(direct_physical, layout)), original_physical
    )
    np.testing.assert_array_equal(
        np.ma.getmaskarray(_channel_values(restored, layout)), expected_mask
    )
    np.testing.assert_array_equal(
        _channel_values(digital.to_digital(), layout).mask, expected_mask
    )
    np.testing.assert_array_equal(
        _channel_values(restored, layout).compressed(), values.compressed()
    )
    legacy_physical = direct_physical.to_legacy_record()
    legacy_values = (
        legacy_physical.p_signal[:, 0]
        if layout == "uniform"
        else legacy_physical.e_p_signal[0]
    )
    np.testing.assert_array_equal(np.isnan(legacy_values), expected_mask)

    with pytest.raises(ValueError, match="format 8.*no missing-sample marker"):
        digital.to_legacy_record()
    destination = tmp_path / "unsupported"
    with pytest.raises(ValueError, match="format 8.*no missing-sample marker"):
        digital.write(destination)
    assert not destination.with_suffix(".hea").exists()
    assert not destination.with_suffix(".dat").exists()

    digital.write(tmp_path / "copy", formats="16")
    reread = wfdb.read_record(tmp_path / "copy", kind="digital", layout=layout)
    np.testing.assert_array_equal(
        np.ma.getmaskarray(_channel_values(reread, layout)), expected_mask
    )
    np.testing.assert_array_equal(
        _channel_values(reread, layout).compressed(), values.compressed()
    )
    np.testing.assert_array_equal(np.asarray(values), original_data)

    direct_physical.write(tmp_path / "physical_copy", formats="16")
    physical_reread = wfdb.read_record(
        tmp_path / "physical_copy", kind="physical", layout=layout
    )
    np.testing.assert_array_equal(
        np.isnan(_channel_values(physical_reread, layout)), expected_mask
    )


@pytest.mark.parametrize("layout", ["uniform", "expanded"])
def test_all_gap_format8_window_and_legacy_error(tmp_path, layout):
    """A gap-only window has a mask and no fabricated legacy sample value."""
    path = _format8_gap(tmp_path, gap_first=False)
    read = wfdb.read_record(path, kind="digital", layout=layout, start=9, stop=11)
    assert np.ma.getmaskarray(_channel_values(read, layout)).all()
    with pytest.raises(ValueError, match="format 8.*no missing-sample marker"):
        read.to_legacy_record()


def test_unmasked_format8_legacy_projection_stays_valid():
    """A format 8 read with no gap still projects to a legacy Record."""
    read = wfdb.read_record(
        "sample-data/binformats",
        kind="digital",
        layout="expanded",
        channels=[0],
        stop=8,
    )
    legacy = read.to_legacy_record()
    np.testing.assert_array_equal(legacy.e_d_signal[0], read.signals.values[0])

    physical = wfdb.read_record(
        "sample-data/binformats",
        kind="physical",
        layout="expanded",
        channels=[0],
        stop=8,
    )
    np.testing.assert_array_equal(
        physical.to_digital().signals.values[0], read.signals.values[0]
    )


@pytest.mark.parametrize("layout", ["uniform", "expanded"])
def test_format8_and_16_gap_convert_together(tmp_path, layout):
    """A markerless channel does not affect conversion of another channel."""
    for source, target in (("binformats.d0", "part.d0"), ("binformats.d1", "part.d1")):
        shutil.copy(f"sample-data/{source}", tmp_path / target)
    (tmp_path / "part.hea").write_text(
        "part 2 200 8\n"
        "part.d0 8 200/mV 12 0 -2047 -31143 0 I\n"
        "part.d1 16 200/mV 16 0 -32766 -750 0 II\n"
    )
    (tmp_path / "multi.hea").write_text("multi/2 2 200 12\npart 8\n~ 4\n")
    path = tmp_path / "multi"
    digital = wfdb.read_record(path, kind="digital", layout=layout)
    physical = digital.to_physical()
    restored = physical.to_digital()
    direct = wfdb.read_record(path, kind="physical", layout=layout).to_digital()
    for original, converted, from_physical in zip(
        digital.signals.values if layout == "expanded" else digital.signals.values.T,
        restored.signals.values if layout == "expanded" else restored.signals.values.T,
        direct.signals.values if layout == "expanded" else direct.signals.values.T,
    ):
        assert np.ma.getmaskarray(converted)[-4:].all()
        np.testing.assert_array_equal(converted.compressed(), original.compressed())
        np.testing.assert_array_equal(from_physical.compressed(), original.compressed())


def test_legacy_adc_rejects_format8_nan_clearly():
    """The shared ADC helper rejects a NaN with no digital marker."""
    record = read_mutable_record(
        "sample-data/binformats",
        kind="physical",
        layout="uniform",
        channels=[0],
        stop=8,
    )
    record.p_signal[2, 0] = np.nan
    with pytest.raises(ValueError, match="without a missing-sample marker"):
        record.adc()


def test_legacy_adc_converts_format8_without_gaps():
    """Legacy Record.adc can convert format 8 values without missing samples."""
    physical = wfdb.rdrecord("sample-data/binformats", physical=True, sampto=8)
    digital = wfdb.rdrecord("sample-data/binformats", physical=False, sampto=8)
    np.testing.assert_array_equal(physical.adc(), digital.d_signal)
