"""Modern metadata preserves uncalibrated gains independently of conversion."""

import numpy as np
import pytest

import wfdb


def _uncalibrated_record(tmp_path):
    (tmp_path / "a.dat").write_bytes(np.array([1, 2, 3], dtype="<i2").tobytes())
    (tmp_path / "b.dat").write_bytes(np.array([4, 5, 6], dtype="<i2").tobytes())
    (tmp_path / "u.hea").write_text(
        "u 2 125 3\na.dat 16 0(0)/mV 0 0 1 6 0 A\nb.dat 16\n"
    )
    return tmp_path / "u"


def test_uncalibrated_modern_header_and_record_metadata(tmp_path):
    """An omitted or zero gain remains distinguishable from gain 200."""
    path = _uncalibrated_record(tmp_path)
    header = wfdb.read_header(path)
    assert [signal.adc_gain for signal in header.signals] == [None, None]
    assert [signal.adc_res for signal in header.signals] == [None, None]

    digital = wfdb.read_record(path, kind="digital", layout="uniform")
    assert [signal.adc_gain for signal in digital.metadata.signals] == [None, None]
    assert [channel.storage.adc_res for channel in digital.metadata.channels] == [
        None,
        None,
    ]
    np.testing.assert_array_equal(
        digital.to_physical().signals.values, np.array([[1, 4], [2, 5], [3, 6]]) / 200
    )
    physical = wfdb.read_record(path, kind="physical", layout="uniform")
    np.testing.assert_array_equal(
        physical.signals.values, np.array([[1, 4], [2, 5], [3, 6]]) / 200
    )

    legacy_header = wfdb.rdheader(path)
    assert legacy_header.adc_gain == [200.0, 200.0]
    assert legacy_header.adc_res == [0, None]
    legacy_record = wfdb.rdrecord(path, physical=False)
    assert legacy_record.adc_gain == [200.0, 200.0]
    assert legacy_record.adc_res == [0, None]


@pytest.mark.parametrize("kind", ["digital", "physical"])
def test_uncalibrated_write_round_trip(tmp_path, kind):
    """The modern writer stores zero gain after either kind of read."""
    path = _uncalibrated_record(tmp_path)
    read = wfdb.read_record(path, kind=kind, layout="uniform")
    read.write(tmp_path / f"copy_{kind}")
    reread = wfdb.read_header(tmp_path / f"copy_{kind}")
    assert [signal.adc_gain for signal in reread.signals] == [None, None]
    lines = (tmp_path / f"copy_{kind}.hea").read_text().splitlines()[1:]
    assert all(" 0.0(" in line for line in lines)
    actual = wfdb.read_record(
        tmp_path / f"copy_{kind}", kind="physical", layout="uniform"
    )
    np.testing.assert_array_equal(
        actual.signals.values, read.to_physical().signals.values
    )


def test_segmented_metadata_reports_uncalibrated_gain(tmp_path):
    """The selected master channels expose the same modern defaults."""
    _uncalibrated_record(tmp_path)
    (tmp_path / "multi.hea").write_text("multi/1 2 125 3\nu 3\n")
    parts = wfdb.read_segments(tmp_path / "multi", kind="digital", layout="uniform")
    assert [channel.logical.adc_gain for channel in parts.metadata.channels] == [
        None,
        None,
    ]
    assert [channel.storage.adc_res for channel in parts.metadata.channels] == [
        None,
        None,
    ]


def test_conflicting_segment_gains_do_not_write_uncalibrated_header(tmp_path):
    """Unknown combined calibration is distinct from an uncalibrated source."""
    source = "sample-data/multi-segment/s25047/s25047-2704-05-04-10-44"
    read = wfdb.read_record(
        source, kind="physical", layout="uniform", start=0, stop=5000
    )
    assert all(signal.adc_gain is None for signal in read.metadata.signals)
    target = tmp_path / "copy"
    read.write(target)
    written = wfdb.read_header(target)
    assert [signal.adc_gain for signal in written.signals] == [86, 86, 1.25]
    assert [signal.baseline for signal in written.signals] == [0, 0, -100]


@pytest.mark.parametrize(
    "fmt", ["0", "8", "16", "32", "80", "160", "212", "310", "311"]
)
@pytest.mark.parametrize("declared", ["", " 0"])
def test_adc_resolution_not_given_is_unknown(tmp_path, fmt, declared):
    """A missing or zero ADC resolution is unknown, whatever the format."""
    (tmp_path / "r.hea").write_text(f"r 1 125 1\n~ {fmt} 200/mV{declared}\n")
    assert wfdb.read_header(tmp_path / "r").signals[0].adc_res is None


def test_given_adc_resolution_is_kept(tmp_path):
    """A given ADC resolution is reported as written."""
    (tmp_path / "r.hea").write_text("r 1 125 1\n~ 16 200/mV 11\n")
    assert wfdb.read_header(tmp_path / "r").signals[0].adc_res == 11
