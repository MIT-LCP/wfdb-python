"""Missing samples beyond the end of a skewed format-8 signal."""

import numpy as np
import pytest

import wfdb


def _record(tmp_path, samples_per_frame):
    """Create a short difference-encoded signal with a two-frame skew."""
    name = f"skew{samples_per_frame}"
    (tmp_path / f"{name}.dat").write_bytes(bytes([1] * (8 * samples_per_frame)))
    fmt = "8" if samples_per_frame == 1 else f"8x{samples_per_frame}"
    (tmp_path / f"{name}.hea").write_text(
        f"{name} 1 125 8\n{name}.dat {fmt}:2 200/mV 12 0 0 0 0 I\n"
    )
    return tmp_path / name


def _channel(read, layout):
    """Get the only channel's samples in either layout."""
    return read.signals.values[:, 0] if layout == "uniform" else read.signals.values[0]


@pytest.mark.parametrize("samples_per_frame", [1, 2])
@pytest.mark.parametrize("layout", ["uniform", "expanded"])
def test_modern_skew_tail_has_mask_and_nan(tmp_path, samples_per_frame, layout):
    """Aligned format-8 tails remain missing through read and conversion."""
    path = _record(tmp_path, samples_per_frame)
    digital = wfdb.read_signals(path, kind="digital", layout=layout)
    values = _channel(digital, layout)
    factor = 1 if layout == "uniform" else samples_per_frame
    expected_mask = [False] * (6 * factor) + [True] * (2 * factor)
    np.testing.assert_array_equal(np.ma.getmaskarray(values), expected_mask)
    expected_values = (
        np.arange(1, 7, dtype=values.dtype) * 2 + 4
        if layout == "uniform" and samples_per_frame == 2
        else np.arange(1, 6 * factor + 1, dtype=values.dtype) + 2 * samples_per_frame
    )
    np.testing.assert_array_equal(values.compressed(), expected_values)

    physical = wfdb.read_signals(path, kind="physical", layout=layout)
    np.testing.assert_array_equal(np.isnan(_channel(physical, layout)), expected_mask)
    np.testing.assert_array_equal(
        np.isnan(_channel(digital.to_physical(), layout)), expected_mask
    )
    np.testing.assert_array_equal(
        np.ma.getmaskarray(_channel(physical.to_digital(), layout)), expected_mask
    )
    with pytest.raises(ValueError, match="format 8.*no missing-sample marker"):
        digital.to_legacy_record()

    raw = wfdb.read_signals(path, kind="digital", layout=layout, signal_alignment="raw")
    assert not np.ma.getmaskarray(_channel(raw, layout)).any()
    unskewed = wfdb.read_signals(path, kind="digital", layout=layout, stop=6)
    assert not np.ma.getmaskarray(_channel(unskewed, layout)).any()


@pytest.mark.parametrize("kind", ["digital", "physical"])
def test_windowed_tail_marks_only_missing_frames(tmp_path, kind):
    """A window that partly overlaps the tail retains valid samples."""
    path = _record(tmp_path, 1)
    read = wfdb.read_signals(path, kind=kind, layout="uniform", start=4, stop=7)
    if kind == "digital":
        np.testing.assert_array_equal(read.signals.values.mask[:, 0], [0, 0, 1])
        np.testing.assert_array_equal(read.signals.values[:2, 0], [7, 8])
    else:
        np.testing.assert_allclose(read.signals.values[:2, 0], [7 / 200, 8 / 200])
        assert np.isnan(read.signals.values[-1, 0])


def test_skewed_format8_can_write_with_missing_marker(tmp_path):
    """A masked skew tail can be stored using a format with a marker."""
    path = _record(tmp_path, 1)
    read = wfdb.read_signals(path, kind="digital", layout="uniform")
    read.write(tmp_path / "copy", formats="16", signal_alignment="aligned")
    reread = wfdb.read_signals(tmp_path / "copy", kind="digital", layout="uniform")
    np.testing.assert_array_equal(reread.signals.values.mask, read.signals.values.mask)
    np.testing.assert_array_equal(
        reread.signals.values.compressed(), read.signals.values.compressed()
    )


def test_legacy_digital_read_rejects_unrepresentable_tail(tmp_path):
    """A digital Record gives a clear error instead of a NumPy TypeError."""
    path = _record(tmp_path, 1)
    with pytest.raises(ValueError, match="format 8 has no missing-sample marker"):
        wfdb.rdrecord(path, physical=False)
    raw = wfdb.rdrecord(path, physical=False, ignore_skew=True)
    np.testing.assert_array_equal(raw.d_signal[:, 0], np.arange(1, 9))


@pytest.mark.parametrize("samples_per_frame", [1, 2])
@pytest.mark.parametrize("smooth_frames", [False, True])
def test_legacy_physical_read_uses_nan(tmp_path, samples_per_frame, smooth_frames):
    """A physical Record can represent the missing skew tail as NaN."""
    path = _record(tmp_path, samples_per_frame)
    read = wfdb.rdrecord(path, smooth_frames=smooth_frames)
    values = read.p_signal[:, 0] if smooth_frames else read.e_p_signal[0]
    factor = 1 if smooth_frames else samples_per_frame
    np.testing.assert_array_equal(
        np.isnan(values), [False] * (6 * factor) + [True] * (2 * factor)
    )
    window = wfdb.rdrecord(path, sampfrom=4, sampto=7, smooth_frames=smooth_frames)
    values = window.p_signal[:, 0] if smooth_frames else window.e_p_signal[0]
    np.testing.assert_array_equal(
        np.isnan(values), [False] * (2 * factor) + [True] * factor
    )


def test_multisegment_read_keeps_each_skewed_tail(tmp_path):
    """Flattening and segment reads preserve the per-segment masks."""
    _record(tmp_path, 1)
    (tmp_path / "multi.hea").write_text("multi/2 1 125 16\nskew1 8\nskew1 8\n")
    combined = wfdb.read_signals(tmp_path / "multi", kind="digital", layout="uniform")
    np.testing.assert_array_equal(
        combined.signals.values.mask[:, 0],
        [False] * 6 + [True] * 2 + [False] * 6 + [True] * 2,
    )
    segments = wfdb.read_segments(tmp_path / "multi", kind="digital", layout="expanded")
    assert len(segments.segments) == 2
    for segment in segments.segments:
        np.testing.assert_array_equal(
            segment.data.signals.values[0].mask,
            [False] * 6 + [True] * 2,
        )
    legacy = wfdb.rdrecord(tmp_path / "multi", physical=True)
    np.testing.assert_array_equal(
        np.isnan(legacy.p_signal[:, 0]),
        [False] * 6 + [True] * 2 + [False] * 6 + [True] * 2,
    )
    uncombined = wfdb.rdrecord(tmp_path / "multi", physical=True, m2s=False)
    for segment in uncombined.segments:
        np.testing.assert_array_equal(
            np.isnan(segment.p_signal[:, 0]), [False] * 6 + [True] * 2
        )


def test_expanded_skew_marks_every_sample_in_missing_frames(tmp_path):
    """The shared decoder accounts for samples per frame when filling a tail."""
    (tmp_path / "other.dat").write_bytes(np.arange(16, dtype="<i2").tobytes())
    (tmp_path / "other.hea").write_text(
        "other 1 125 8\nother.dat 16x2:2 200/mV 16 0 0 0 0 I\n"
    )
    read = wfdb.read_signals(tmp_path / "other", kind="digital", layout="expanded")
    np.testing.assert_array_equal(
        read.signals.values[0].mask,
        [False] * 12 + [True] * 4,
    )


def test_selected_channels_keep_their_own_tail_masks(tmp_path):
    """A format-8 tail does not mark another format or move when reordered."""
    _record(tmp_path, 1)
    (tmp_path / "plain.dat").write_bytes(np.arange(8, dtype="<i2").tobytes())
    (tmp_path / "mixed.hea").write_text(
        "mixed 2 125 8\n"
        "skew1.dat 8:2 200/mV 12 0 0 0 0 I\n"
        "plain.dat 16 200/mV 16 0 0 0 0 II\n"
    )
    read = wfdb.read_signals(
        tmp_path / "mixed",
        kind="digital",
        layout="uniform",
        channels=[1, 0],
    )
    assert not read.signals.values.mask[:, 0].any()
    np.testing.assert_array_equal(
        read.signals.values.mask[:, 1], [False] * 6 + [True] * 2
    )
    legacy = wfdb.rdrecord(tmp_path / "mixed", physical=False, channels=[1])
    np.testing.assert_array_equal(legacy.d_signal[:, 0], np.arange(8))
