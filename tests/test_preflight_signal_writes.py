"""Modern writers reject unencodable samples before creating output files."""

import warnings

import numpy as np
import pytest

import wfdb
from tests._legacy_reader import read_mutable_record
from wfdb.io import _signal


@pytest.mark.parametrize("writer", ["record", "read", "arrays"])
@pytest.mark.parametrize("kind", ["digital", "physical"])
@pytest.mark.parametrize("layout", ["uniform", "expanded"])
@pytest.mark.parametrize("archive", [False, True])
def test_out_of_range_sample_leaves_no_files(tmp_path, writer, kind, layout, archive):
    """All modern writers fail before creating a header, data, or archive file."""
    source = "sample-data/100"
    destination = tmp_path / ("bad.wfdb" if archive else "bad")
    value = 5000 if kind == "digital" else 1e6

    if writer == "record":
        record = read_mutable_record(source, kind=kind, layout=layout, stop=5)
        values = getattr(
            record,
            ("e_" if layout == "expanded" else "")
            + ("d_signal" if kind == "digital" else "p_signal"),
        )
        if layout == "expanded":
            values[0][0] = value
        else:
            values[0, 0] = value

        def write():
            wfdb.write_record(destination, record)
    else:
        read = wfdb.read_record(source, kind=kind, layout=layout, stop=5)
        values = read.signals.values
        if layout == "expanded":
            values[0][0] = value
        else:
            values[0, 0] = value
        if writer == "read":

            def write():
                read.write(destination)

        else:

            def write():
                wfdb.write_signals(
                    destination,
                    values,
                    fs=360,
                    kind=kind,
                    formats="212",
                    channel_names=["MLII", "V5"],
                    units=["mV", "mV"],
                    samples_per_frame=[1, 1] if layout == "expanded" else None,
                    adc_gain=[200.0, 200.0],
                    baseline=[0, 0],
                )

    message = "format 212" if kind == "digital" else "physical channel 0"
    with pytest.raises(ValueError, match=message):
        write()
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("writer", ["record", "read", "arrays"])
def test_physical_marker_collision_leaves_no_files(tmp_path, writer):
    """A real physical sample cannot encode as format 212's missing marker."""
    source = "sample-data/100"
    record = read_mutable_record(source, kind="physical", layout="uniform", stop=5)
    record.p_signal[0, 0] = (-2048 - record.baseline[0]) / record.adc_gain[0]
    destination = tmp_path / "bad"
    if writer == "record":

        def write():
            wfdb.write_record(destination, record)

    elif writer == "read":
        read = wfdb.read_record(source, kind="physical", layout="uniform", stop=5)
        read.signals.values[0, 0] = record.p_signal[0, 0]

        def write():
            read.write(destination)

    else:

        def write():
            wfdb.write_signals(
                destination,
                record.p_signal,
                fs=record.fs,
                kind="physical",
                formats="212",
                channel_names=record.sig_name,
                units=record.units,
                adc_gain=record.adc_gain,
                baseline=record.baseline,
            )

    with pytest.raises(ValueError, match="missing marker -2048"):
        write()
    assert list(tmp_path.iterdir()) == []


def test_record_digital_missing_marker_is_still_writable(tmp_path):
    """A digital Record uses the reserved value to represent a missing sample."""
    record = read_mutable_record(
        "sample-data/100", kind="digital", layout="uniform", stop=5
    )
    record.d_signal[0, 0] = -2048
    destination = tmp_path / "missing"
    wfdb.write_record(destination, record)
    result = read_mutable_record(destination, kind="physical", layout="uniform")
    assert np.isnan(result.p_signal[0, 0])


def test_physical_preflight_uses_rounded_sample_bounds(tmp_path):
    """Rounding near a format boundary matches the actual ADC conversion."""
    options = dict(
        fs=125,
        kind="physical",
        formats="212",
        channel_names=["I"],
        units=["mV"],
        adc_gain=[1.0],
        baseline=[0],
    )
    good = tmp_path / "good"
    wfdb.write_signals(good, np.array([[2047.49], [-2047.49]]), **options)
    result = read_mutable_record(good, kind="digital", layout="uniform")
    np.testing.assert_array_equal(result.d_signal[:, 0], [2047, -2047])

    for index, value in enumerate((2047.5, -2047.5)):
        bad = tmp_path / f"bad_{index}"
        with pytest.raises(ValueError):
            wfdb.write_signals(bad, np.array([[value]]), **options)
        assert not list(tmp_path.glob(f"bad_{index}*"))


@pytest.mark.parametrize("fmt", _signal.WRITABLE_FMTS)
def test_writable_format_marker_is_lower_bound(fmt):
    """Extrema checking relies on each reserved marker being the minimum."""
    assert _signal._digi_nan(fmt) == _signal.SAMPLE_VALUE_RANGE[fmt][0]


@pytest.mark.parametrize("writer", ["record", "read", "arrays"])
@pytest.mark.parametrize("value", [np.inf, 1e300])
def test_bad_physical_value_raises_without_numpy_warning(tmp_path, writer, value):
    """Known calibration is checked before ADC can warn about an integer cast."""
    destination = tmp_path / "bad"
    source = "sample-data/100"
    if writer == "record":
        record = read_mutable_record(source, kind="physical", layout="uniform", stop=5)
        record.p_signal[0, 0] = value

        def write():
            wfdb.write_record(destination, record)

    elif writer == "read":
        read = wfdb.read_record(source, kind="physical", layout="uniform", stop=5)
        read.signals.values[0, 0] = value

        def write():
            read.write(destination)

    else:

        def write():
            wfdb.write_signals(
                destination,
                np.array([[value]]),
                fs=125,
                kind="physical",
                formats="212",
                channel_names=["I"],
                units=["mV"],
                adc_gain=[200.0],
                baseline=[0],
            )

    message = "infinity" if np.isinf(value) else "valid range"
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        with pytest.raises(ValueError, match=message):
            write()
    assert not list(tmp_path.iterdir())
