import pytest

import wfdb

SIG = "100.dat 16 200 12 0 0 0 0 ECG\n"


def _write(tmp_path, text):
    path = tmp_path / "r.hea"
    path.write_text(text)
    return str(path)


@pytest.mark.parametrize(
    "text",
    [
        "r 1 360x 10\n" + SIG,
        "r 1 360 10 12:00:00 01/01/2000 extra\n" + SIG,
        "r 1 360 10\n~ 0 200x/mV 12 0 0 0 0 x\n",
        "r/1 0 360 10\nsegment 10x\n",
    ],
)
def test_malformed_header_line_is_rejected(tmp_path, text):
    with pytest.raises(ValueError, match="invalid syntax"):
        wfdb.read_header(_write(tmp_path, text))


def test_trailing_whitespace_and_units_without_slash_are_accepted(tmp_path):
    text = "r 1 360 10  \t\n100.dat 16 200(1024)mV 12 0 0 0 0 ECG  \t\n"
    header = wfdb.read_header(_write(tmp_path, text))

    assert (header.fs, header.n_frames) == (360, 10)
    signal = header.signals[0]
    assert (signal.adc_gain, signal.baseline, signal.units) == (200.0, 1024, "mV")


def test_leading_plus_in_numeric_header_fields_is_accepted(tmp_path):
    text = (
        "t 1 +360/+10(+2.5) 10\n"
        "100.dat 16 +200(0)/mV 12 0 0 0 0 ECG\n"
    )
    header = wfdb.read_header(_write(tmp_path, text))

    assert header.fs == 360
    assert header.counter_frequency == 10
    assert header.base_counter == 2.5
    assert header.n_frames == 10
    assert header.signals[0].adc_gain == 200.0
