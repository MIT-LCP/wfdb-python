"""Flattened multi-segment writes preserve their chosen signal values."""

import numpy as np
import pytest

import wfdb


@pytest.mark.parametrize("expanded", [False, True])
def test_reformatted_flattened_write_uses_existing_digital_values(tmp_path, expanded):
    """Changing file format does not reinterpret digital values with new gains."""
    record = wfdb.rdrecord(
        "sample-data/multi-segment/041s/041s",
        sampto=200,
        smooth_frames=not expanded,
    )
    record.record_name = "flat"
    record.file_name = ["flat.dat"] * record.n_sig
    record.fmt[0] = "16"
    if expanded:
        record.e_d_signal = record.adc(expanded=True)
        expected = record.dac(expanded=True)
        physical = record.e_p_signal[0]
    else:
        record.d_signal = record.adc()
        expected = record.dac()
        physical = record.p_signal[:, 0]
    sample = np.flatnonzero(np.isfinite(physical))[0]
    physical[sample] += 1.0

    record.wrsamp(expanded=expanded, write_dir=str(tmp_path))
    written = wfdb.rdrecord(str(tmp_path / "flat"), smooth_frames=not expanded)
    assert written.fmt == ["32"] * record.n_sig
    if expanded:
        for actual, wanted in zip(written.e_p_signal, expected):
            np.testing.assert_allclose(actual, wanted, rtol=0, atol=1e-9)
        assert not np.isclose(written.e_p_signal[0][sample], physical[sample])
    else:
        np.testing.assert_allclose(written.p_signal, expected, rtol=0, atol=1e-9)
        assert not np.isclose(written.p_signal[sample, 0], physical[sample])


def test_reformatted_flattened_write_without_digital_values(tmp_path):
    """A physical-only flattened record still chooses new calibration."""
    record = wfdb.rdrecord("sample-data/multi-segment/041s/041s", sampto=20)
    record.record_name = "flat"
    record.file_name = ["flat.dat"] * record.n_sig
    record.fmt[0] = "16"
    expected = record.p_signal.copy()

    record.wrsamp(write_dir=str(tmp_path))
    written = wfdb.rdrecord(str(tmp_path / "flat"))

    assert written.fmt == ["32"] * record.n_sig
    np.testing.assert_allclose(written.p_signal, expected, rtol=0, atol=1e-6)
