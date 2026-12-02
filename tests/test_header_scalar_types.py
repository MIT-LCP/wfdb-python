"""Check NumPy scalar types accepted in WFDB header fields."""

import numpy as np
import pytest

import wfdb


@pytest.mark.parametrize(
    "scalar",
    [np.uint8(1), np.uint32(1), np.longlong(1), np.dtype("l").type(1)],
    ids=["uint8", "uint32", "longlong", "platform-long"],
)
def test_header_accepts_numpy_integer_scalars(scalar):
    """Header validation accepts unsigned and platform-specific integers."""
    record = wfdb.Record(
        n_sig=1,
        fmt=["16"],
        file_name=["test.dat"],
        baseline=[scalar],
        init_value=[scalar],
        adc_gain=[np.float16(200)],
    )

    record.check_field("baseline")
    record.check_field("init_value")
    record.check_field("adc_gain")


def test_numpy_scalars_write_and_read_round_trip(tmp_path):
    """NumPy gain and baseline survive a header and signal round trip."""
    digital = np.array([[1000], [1024], [1200]], dtype=np.int16)
    wfdb.wrsamp(
        "test",
        fs=360,
        units=["mV"],
        sig_name=["I"],
        d_signal=digital,
        fmt=["16"],
        adc_gain=[np.float16(200)],
        baseline=[np.uint16(1024)],
        write_dir=str(tmp_path),
    )

    assert "200.0(1024)/mV" in (tmp_path / "test.hea").read_text()
    actual = wfdb.rdrecord(str(tmp_path / "test"), physical=False)
    np.testing.assert_array_equal(actual.d_signal, digital)
    assert actual.adc_gain == [200.0]
    assert actual.baseline == [1024]
