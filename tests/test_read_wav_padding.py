import struct

import numpy as np
import pytest

from wfdb.io.convert import read_wav


def _write_wav(path, samples, channels=1, sample_width=1, trailer=b"", declared=None):
    data = bytes(samples)
    block_align = channels * sample_width
    fmt = struct.pack(
        "<4sIHHIIHH",
        b"fmt ",
        16,
        1,
        channels,
        8000,
        8000 * block_align,
        block_align,
        8 * sample_width,
    )
    size = len(data) if declared is None else declared
    body = b"WAVE" + fmt + b"data" + struct.pack("<I", size) + data + trailer
    path.write_bytes(b"RIFF" + struct.pack("<I", len(body)) + body)
    return str(path)


@pytest.mark.parametrize("count", [1, 2, 3, 4, 101, 102])
@pytest.mark.parametrize("padded", [False, True])
def test_odd_data_chunk_padding(tmp_path, count, padded):
    samples = bytes([127, 128, 129][i % 3] for i in range(count))
    trailer = bytes([0]) if padded and count % 2 else b""
    path = _write_wav(tmp_path / "in.wav", samples, trailer=trailer)

    record = read_wav(path)

    expected = [[value - 128] for value in samples]
    assert record.sig_len == count
    np.testing.assert_array_equal(record.d_signal, expected)
    assert record.init_value == expected[0]


def test_odd_multichannel_data_chunk_padding(tmp_path):
    path = _write_wav(
        tmp_path / "in.wav", [127, 128, 129], channels=3, trailer=bytes([0])
    )
    record = read_wav(path)
    assert record.sig_len == 1
    np.testing.assert_array_equal(record.d_signal, [[-1, 0, 1]])


@pytest.mark.parametrize(
    ("samples", "sample_width", "trailer", "declared"),
    [
        ([127, 128, 129], 1, bytes([0, 0]), None),
        ([127, 128], 1, bytes([0]), None),
        ([127, 128], 1, b"", 3),
        ([127, 128, 129], 1, b"", 5),
        ([1, 0, 2, 0], 2, bytes([0]), None),
        ([1, 0, 2, 0], 2, b"", 6),
    ],
)
def test_incorrect_data_chunk_length(
    tmp_path, samples, sample_width, trailer, declared
):
    path = _write_wav(
        tmp_path / "in.wav",
        samples,
        sample_width=sample_width,
        trailer=trailer,
        declared=declared,
    )
    with pytest.raises(Exception, match="Data chunk has incorrect length"):
        read_wav(path)
