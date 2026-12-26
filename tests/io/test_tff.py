import struct

import numpy as np
import pytest

from wfdb.io.convert.tff import rdtff


def _tag(tag, data):
    """Return a header element, padded to a multiple of 4 bytes."""
    return struct.pack(">HH", tag, len(data)) + data + b"\x00" * (-len(data) % 4)


@pytest.mark.parametrize(
    ("sensors", "expected_names"),
    [
        ([79, 1], ["ecg_0", "emg_0"]),
        ([79, 1, 0, 0], ["ecg_0", "emg_0"]),
        ([0, 79, 0, 1], ["ecg_0", "emg_0"]),
    ],
)
def test_unused_channels(tmp_path, sensors, expected_names):
    """Unused channels have no name and no samples."""
    expected = np.array([[1, -10], [2, -20], [3, -30], [4, -40]])
    header = (
        _tag(1003, struct.pack(">H", 1000))
        + _tag(1007, bytes(sensors))
        + _tag(3, bytes([128 + 16]))
        + _tag(101, struct.pack(">I", 0))
        + _tag(2, b"")
    )
    path = tmp_path / "test.tff"
    path.write_bytes(header + expected.astype(">i2").tobytes())

    signal, fields, _, _ = rdtff(str(path))

    assert fields["n_sig"] == 2
    assert fields["sig_name"] == expected_names
    np.testing.assert_array_equal(signal, expected)
