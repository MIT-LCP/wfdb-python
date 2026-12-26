"""Skewed reads may use complete frames stored past the header's length."""

import numpy as np
import pytest

import wfdb
from wfdb.io._signal import wr_dat_file


def _channel(read, layout, index):
    values = read.signals.values
    return values[:, index] if layout == "uniform" else values[index]


def _format16_record(tmp_path, *, offset=0, truncated=False):
    frames = np.array(
        [[1, 7], [2, -7], [3, 10], [4, 20], [0, 30], [0, 40]],
        dtype="<i2",
    )
    if truncated:
        frames = frames[:4]
    (tmp_path / "skew.dat").write_bytes(bytes(offset) + frames.tobytes())
    suffix = f"+{offset}" if offset else ""
    (tmp_path / "skew.hea").write_text(
        "skew 2 250 4\n"
        f"skew.dat 16{suffix} 200/mV 12 0 1 10 0 a\n"
        f"skew.dat 16:2{suffix} 200/mV 12 0 10 100 0 b\n"
    )
    return tmp_path / "skew"


@pytest.mark.parametrize("offset", [0, 8])
@pytest.mark.parametrize("layout", ["uniform", "expanded"])
@pytest.mark.parametrize("truncated", [False, True])
def test_format16_skew_tail_and_byte_offset(tmp_path, offset, layout, truncated):
    """Both readers align stored tails and mask only genuinely absent frames."""
    path = _format16_record(tmp_path, offset=offset, truncated=truncated)
    digital = wfdb.read_record(path, kind="digital", layout=layout)
    expected = [10, 20, 30, 40] if not truncated else [10, 20]
    np.testing.assert_array_equal(_channel(digital, layout, 1).compressed(), expected)
    np.testing.assert_array_equal(
        np.ma.getmaskarray(_channel(digital, layout, 1)),
        [False, False, truncated, truncated],
    )
    np.testing.assert_array_equal(_channel(digital, layout, 0), [1, 2, 3, 4])

    physical = wfdb.read_record(path, kind="physical", layout=layout)
    np.testing.assert_array_equal(
        np.isnan(_channel(physical, layout, 1)),
        [False, False, truncated, truncated],
    )
    raw = wfdb.read_record(path, kind="digital", layout=layout, signal_alignment="raw")
    np.testing.assert_array_equal(_channel(raw, layout, 1), [7, -7, 10, 20])
    assert not np.ma.getmaskarray(_channel(raw, layout, 1)).any()

    legacy = wfdb.rdrecord(path, physical=False, smooth_frames=layout == "uniform")
    legacy_values = (
        legacy.d_signal[:, 1] if layout == "uniform" else legacy.e_d_signal[1]
    )
    marker = -32768
    np.testing.assert_array_equal(
        legacy_values, [10, 20, marker, marker] if truncated else [10, 20, 30, 40]
    )
    legacy_physical = wfdb.rdrecord(
        path, physical=True, smooth_frames=layout == "uniform"
    )
    physical_values = (
        legacy_physical.p_signal[:, 1]
        if layout == "uniform"
        else legacy_physical.e_p_signal[1]
    )
    np.testing.assert_array_equal(
        np.isnan(physical_values), [False, False, truncated, truncated]
    )
    legacy_raw = wfdb.rdrecord(
        path,
        physical=False,
        smooth_frames=layout == "uniform",
        ignore_skew=True,
    )
    raw_values = (
        legacy_raw.d_signal[:, 1] if layout == "uniform" else legacy_raw.e_d_signal[1]
    )
    np.testing.assert_array_equal(raw_values, [7, -7, 10, 20])
    physical_raw = wfdb.read_record(
        path, kind="physical", layout=layout, signal_alignment="raw"
    )
    np.testing.assert_allclose(
        _channel(physical_raw, layout, 1), np.array([7, -7, 10, 20]) / 200
    )


@pytest.mark.parametrize("layout", ["uniform", "expanded"])
def test_two_different_nonzero_skews(tmp_path, layout):
    """Each channel is shifted by its own skew, not by the largest one."""
    frames = np.array([[1, 10], [2, 20], [3, 30], [4, 40], [5, 50]], dtype="<i2")
    (tmp_path / "skew.dat").write_bytes(frames.tobytes())
    (tmp_path / "skew.hea").write_text(
        "skew 2 250 3\n"
        "skew.dat 16:2 200/mV 16 0 3 12 0 a\n"
        "skew.dat 16:1 200/mV 16 0 20 90 0 b\n",
        encoding="ascii",
    )
    record = wfdb.read_record(tmp_path / "skew", kind="digital", layout=layout)
    np.testing.assert_array_equal(_channel(record, layout, 0), [3, 4, 5])
    np.testing.assert_array_equal(_channel(record, layout, 1), [20, 30, 40])
    window = wfdb.read_record(
        tmp_path / "skew", kind="digital", layout=layout, start=1, stop=2
    )
    np.testing.assert_array_equal(_channel(window, layout, 0), [4])
    np.testing.assert_array_equal(_channel(window, layout, 1), [30])


@pytest.mark.parametrize("offset", [0, 8])
def test_short_window_does_not_include_extra_frames(tmp_path, offset):
    """A read ending before the declared tail returns only the selected window."""
    path = _format16_record(tmp_path, offset=offset)
    modern = wfdb.read_record(path, kind="digital", layout="expanded", start=1, stop=3)
    np.testing.assert_array_equal(modern.signals.values[1], [20, 30])
    assert not np.ma.getmaskarray(modern.signals.values[1]).any()
    legacy = wfdb.rdrecord(path, physical=False, sampfrom=1, sampto=3)
    np.testing.assert_array_equal(legacy.d_signal[:, 1], [20, 30])


def _packed_triplet(fmt, samples):
    """Encode nonnegative 10-bit values for a compact skew-tail fixture."""
    padded = list(samples) + [0] * (-len(samples) % 3)
    encoded = bytearray()
    for a, b, c in zip(padded[::3], padded[1::3], padded[2::3]):
        if fmt == "310":
            encoded.extend(
                [
                    (a & 127) << 1,
                    (a >> 7) | ((c & 31) << 3),
                    (b & 127) << 1,
                    (b >> 7) | ((c >> 5) << 3),
                ]
            )
        else:
            encoded.extend(
                [
                    a & 255,
                    (a >> 8) | ((b & 63) << 2),
                    (b >> 6) | ((c & 15) << 4),
                    c >> 4,
                ]
            )
    return bytes(encoded[: (len(samples) * 4 + 2) // 3])


@pytest.mark.parametrize("fmt", ["212", "310", "311"])
@pytest.mark.parametrize("layout", ["uniform", "expanded"])
def test_packed_format_skew_tail(tmp_path, fmt, layout):
    """Packed formats read complete tail frames even at a partial block."""
    if fmt == "212":
        frames = np.array([[1], [2], [3], [4], [5]], dtype="int16")
        wr_dat_file("packed.dat", fmt, frames, 0, write_dir=str(tmp_path))
        n_sig = 1
        expected = [2, 3, 4, 5]
        signal_lines = f"packed.dat {fmt}:1 200/mV 12 0 0 0 0 a\n"
    else:
        frames = np.array([[1, 10], [2, 20], [3, 30], [4, 40], [5, 50]], dtype="int16")
        (tmp_path / "packed.dat").write_bytes(_packed_triplet(fmt, frames.ravel()))
        n_sig = 2
        expected = [20, 30, 40, 50]
        signal_lines = (
            f"packed.dat {fmt} 200/mV 10 0 0 0 0 a\n"
            f"packed.dat {fmt}:1 200/mV 10 0 0 0 0 b\n"
        )
    (tmp_path / "packed.hea").write_text(f"packed {n_sig} 125 4\n{signal_lines}")
    modern = wfdb.read_record(tmp_path / "packed", kind="digital", layout=layout)
    channel = _channel(modern, layout, n_sig - 1)
    np.testing.assert_array_equal(channel, expected)
    assert not np.ma.getmaskarray(channel).any()
    legacy = wfdb.rdrecord(
        tmp_path / "packed", physical=False, smooth_frames=layout == "uniform"
    )
    legacy_channel = (
        legacy.d_signal[:, -1] if layout == "uniform" else legacy.e_d_signal[-1]
    )
    np.testing.assert_array_equal(legacy_channel, expected)


@pytest.mark.parametrize("layout", ["uniform", "expanded"])
def test_format8_stored_skew_tail_is_not_missing(tmp_path, layout):
    """Format 8 can remain digital when the skewed tail exists on disk."""
    (tmp_path / "diff.dat").write_bytes(bytes([1] * 5))
    (tmp_path / "diff.hea").write_text(
        "diff 1 125 4\ndiff.dat 8:1 200/mV 8 0 0 0 0 a\n"
    )
    modern = wfdb.read_record(tmp_path / "diff", kind="digital", layout=layout)
    np.testing.assert_array_equal(_channel(modern, layout, 0), [2, 3, 4, 5])
    assert not np.ma.getmaskarray(_channel(modern, layout, 0)).any()
    legacy = wfdb.rdrecord(
        tmp_path / "diff", physical=False, smooth_frames=layout == "uniform"
    )
    values = legacy.d_signal[:, 0] if layout == "uniform" else legacy.e_d_signal[0]
    np.testing.assert_array_equal(values, [2, 3, 4, 5])
