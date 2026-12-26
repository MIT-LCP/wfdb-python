"""GQRS detection in signals with missing samples."""

import numpy as np
import pytest

import wfdb
from wfdb import processing

RECORD = "sample-data/100"
FS = 360


@pytest.fixture(scope="module")
def physical():
    """Return the first 100,000 physical samples of one ECG channel."""
    record = wfdb.read_record(RECORD, layout="uniform", stop=100000)
    return np.asarray(record.signals.values[:, 0], dtype=float)


@pytest.fixture(scope="module")
def digital():
    """Return the same samples as a masked digital signal and its calibration."""
    record = wfdb.read_record(RECORD, layout="uniform", kind="digital", stop=100000)
    channel = record.metadata.channels[0]
    return (
        record.signals.values[:, 0],
        channel.logical.adc_gain,
        channel.storage.adc_zero,
    )


@pytest.mark.parametrize(
    ("start", "stop"),
    [(20750, 20950), (20150, 22150), (0, 2000), (97000, 100000)],
)
def test_gqrs_holds_last_valid_sample(physical, start, stop):
    """A gap gives the same beats as a signal that stays constant there."""
    signal = physical.copy()
    held = signal.copy()
    held[start:stop] = signal[start - 1] if start else signal[stop]
    signal[start:stop] = np.nan
    original = signal.copy()

    detected = processing.gqrs_detect(signal=signal, fs=FS)

    expected = processing.gqrs_detect(signal=held, fs=FS)
    np.testing.assert_array_equal(detected, expected)
    np.testing.assert_array_equal(signal, original)


@pytest.mark.parametrize(
    ("start", "stop"),
    [(20750, 20950), (20150, 22150), (0, 2000), (97000, 100000)],
)
def test_gqrs_holds_last_valid_digital_sample(digital, start, stop):
    """Masked digital samples are held like NaN in a physical signal."""
    values, adc_gain, adc_zero = digital
    signal = values.copy()
    signal[start:stop] = np.ma.masked
    held = np.ma.getdata(values).copy()
    held[start:stop] = held[start - 1] if start else held[stop]

    detected = processing.gqrs_detect(
        digital_signal=signal, fs=FS, adc_gain=adc_gain, adc_zero=adc_zero
    )

    expected = processing.gqrs_detect(
        digital_signal=held, fs=FS, adc_gain=adc_gain, adc_zero=adc_zero
    )
    np.testing.assert_array_equal(detected, expected)
    assert np.ma.getmaskarray(signal)[start:stop].all()


def test_gqrs_finds_no_beats_in_gaps(physical):
    """The edges of a gap are not beats."""
    signal = physical.copy()
    beats = processing.gqrs_detect(signal=signal, fs=FS)
    missing = np.zeros(len(signal), dtype=bool)
    for start in range(5000, 95000, 10000):
        missing[start : start + 2000] = True
    signal[missing] = np.nan

    detected = processing.gqrs_detect(signal=signal, fs=FS)

    # Every detection is within 0.1 seconds of a beat of the complete signal
    distance = np.abs(detected[:, np.newaxis] - beats).min(axis=1)
    assert distance.max() <= 36


def test_gqrs_all_samples_missing():
    """A signal without any samples has no beats."""
    detected = processing.gqrs_detect(signal=np.full(5000, np.nan), fs=FS)

    assert len(detected) == 0


def test_gqrs_all_digital_samples_masked():
    """A masked digital signal without any samples has no beats."""
    signal = np.ma.masked_all(5000, dtype=np.int64)

    detected = processing.gqrs_detect(
        digital_signal=signal, fs=FS, adc_gain=200, adc_zero=0
    )

    assert len(detected) == 0
