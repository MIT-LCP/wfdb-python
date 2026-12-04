"""Windowed format-8 decoding must retain the running initial value."""

import shutil

import numpy as np
import pytest

import wfdb
from wfdb.io import _signal


@pytest.mark.parametrize("start", [1, 2, 127, 477, 498])
@pytest.mark.parametrize("kind", ["physical", "digital"])
@pytest.mark.parametrize("layout", ["uniform", "expanded"])
def test_window_matches_full_format8_read(start, kind, layout):
    """A window uses all earlier stored differences in its first value."""
    path = "sample-data/binformats"
    full = wfdb.read_signals(path, kind=kind, layout=layout, channels=[0])
    window = wfdb.read_signals(
        path,
        kind=kind,
        layout=layout,
        channels=[0],
        start=start,
        stop=min(start + 3, 499),
    )
    if layout == "expanded":
        expected = full.signals.values[0][start : start + 3]
        actual = window.signals.values[0]
    else:
        expected = full.signals.values[start : start + 3, :]
        actual = window.signals.values
    np.testing.assert_array_equal(actual, expected)
    if kind == "digital":
        np.testing.assert_array_equal(
            np.ma.getmaskarray(actual), np.ma.getmaskarray(expected)
        )


@pytest.mark.parametrize("start", [2, 477, 498])
@pytest.mark.parametrize("physical", [False, True])
@pytest.mark.parametrize("smooth_frames", [False, True])
def test_legacy_window_matches_full_format8_read(start, physical, smooth_frames):
    """The shared decoder also fixes rdrecord's partial reads."""
    path = "sample-data/binformats"
    full = wfdb.rdrecord(
        path, channels=[0], physical=physical, smooth_frames=smooth_frames
    )
    window = wfdb.rdrecord(
        path,
        channels=[0],
        physical=physical,
        smooth_frames=smooth_frames,
        sampfrom=start,
        sampto=min(start + 3, 499),
    )
    field = (
        ("p_signal" if physical else "d_signal")
        if smooth_frames
        else ("e_p_signal" if physical else "e_d_signal")
    )
    expected = getattr(full, field)
    actual = getattr(window, field)
    if not smooth_frames:
        expected = expected[0]
        actual = actual[0]
    np.testing.assert_array_equal(actual, expected[start : start + 3])


@pytest.mark.parametrize("kind", ["physical", "digital"])
@pytest.mark.parametrize("layout", ["uniform", "expanded"])
def test_format8_segment_window_matches_full_multi_read(tmp_path, kind, layout):
    """A segment's local nonzero start must carry its own difference prefix."""
    shutil.copyfile("sample-data/binformats.d0", tmp_path / "part.dat")
    (tmp_path / "part.hea").write_text(
        "part 1 200 499\npart.dat 8 200/mV 12 0 -2047 -31143 0 sig 0, fmt 8\n"
    )
    (tmp_path / "multi.hea").write_text("multi/2 1 200 998\npart 499\npart 499\n")
    full = wfdb.read_signals(tmp_path / "multi", kind=kind, layout=layout)
    window = wfdb.read_signals(
        tmp_path / "multi",
        kind=kind,
        layout=layout,
        start=499 + 477,
        stop=499 + 480,
    )
    if layout == "expanded":
        expected = full.signals.values[0][976:979]
        actual = window.signals.values[0]
    else:
        expected = full.signals.values[976:979, :]
        actual = window.signals.values
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("layout", ["uniform", "expanded"])
@pytest.mark.parametrize("byte_offset", [0, 3])
@pytest.mark.parametrize("skew", [0, 1])
def test_interleaved_format8_window_with_multiple_samples_per_frame(
    tmp_path, layout, byte_offset, skew, monkeypatch
):
    """The decoded prefix is removed in frames across interleaved channels."""
    deltas = np.array([[0, 1, -1], [2, 3, 1]] * 5, dtype="int8")
    (tmp_path / "interleaved.dat").write_bytes(bytes(byte_offset) + deltas.tobytes())
    offset = f"+{byte_offset}" if byte_offset else ""
    skew_field = f":{skew}" if skew else ""
    (tmp_path / "interleaved.hea").write_text(
        "interleaved 2 125 10\n"
        f"interleaved.dat 8x2{skew_field}{offset} 200/mV 12 0 100 0 0 A\n"
        f"interleaved.dat 8{offset} 200/mV 12 0 -50 0 0 B\n"
    )
    monkeypatch.setattr(_signal, "_FORMAT8_PREFIX_CHUNK_BYTES", 7)
    full = wfdb.read_signals(
        tmp_path / "interleaved", kind="digital", layout=layout, stop=8
    )
    window = wfdb.read_signals(
        tmp_path / "interleaved",
        kind="digital",
        layout=layout,
        start=4,
        stop=7,
    )
    if layout == "uniform":
        np.testing.assert_array_equal(
            window.signals.values, full.signals.values[4:7, :]
        )
    else:
        np.testing.assert_array_equal(
            window.signals.values[0], full.signals.values[0][8:14]
        )
        np.testing.assert_array_equal(
            window.signals.values[1], full.signals.values[1][4:7]
        )
