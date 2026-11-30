"""Legacy Record behavior when physical and digital arrays coexist."""

import numpy as np
import pytest

import wfdb


def _write_and_read_digital(record, directory, *, expanded):
    """Write a record and read back its selected digital representation."""
    directory.mkdir()
    record.wrsamp(expanded=expanded, write_dir=str(directory))
    return wfdb.rdrecord(
        str(directory / record.record_name),
        physical=False,
        smooth_frames=not expanded,
    )


def test_uniform_write_uses_existing_digital_until_refreshed(tmp_path):
    """A uniform write ignores physical edits while digital values exist."""
    record = wfdb.rdrecord("sample-data/100", sampto=8)
    record.d_signal = record.adc()
    old_digital = record.d_signal[0, 0]
    record.p_signal[0, 0] = 0.0

    assert record.to_dataframe().iloc[0, 0] == 0.0
    stale = _write_and_read_digital(record, tmp_path / "stale", expanded=False)
    assert stale.d_signal[0, 0] == old_digital

    record.set_d_features(do_adc=True)
    assert record.d_signal[0, 0] != old_digital
    fresh = _write_and_read_digital(record, tmp_path / "fresh", expanded=False)
    assert fresh.d_signal[0, 0] == record.d_signal[0, 0]


def test_expanded_write_uses_existing_digital_until_refreshed(tmp_path):
    """An expanded write ignores physical edits while digital values exist."""
    record = wfdb.rdrecord("sample-data/mixedsignals", sampto=8, smooth_frames=False)
    record.e_d_signal = record.adc(expanded=True)
    old_digital = record.e_d_signal[5][0]
    record.e_p_signal[5][0] = 0.5

    with pytest.raises(ValueError):
        record.to_dataframe()
    stale = _write_and_read_digital(record, tmp_path / "stale", expanded=True)
    assert stale.e_d_signal[5][0] == old_digital

    record.set_d_features(do_adc=True, expanded=True)
    assert record.e_d_signal[5][0] != old_digital
    fresh = _write_and_read_digital(record, tmp_path / "fresh", expanded=True)
    assert fresh.e_d_signal[5][0] == record.e_d_signal[5][0]


def test_dataframe_prefers_digital_uniform_over_physical_expanded():
    """A DataFrame takes uniform digital values before expanded physical."""
    record = wfdb.rdrecord("sample-data/100", sampto=4, physical=False)
    record.e_p_signal = [np.full(4, 99.0) for _ in range(record.n_sig)]

    np.testing.assert_array_equal(record.to_dataframe().to_numpy(), record.d_signal)


def test_dataframe_prefers_expanded_physical_over_expanded_digital():
    """A DataFrame uses the physical expanded array when both are loaded."""
    record = wfdb.rdrecord("sample-data/100", sampto=4, smooth_frames=False)
    record.e_d_signal = record.adc(expanded=True)
    record.e_p_signal[0][0] = 0.0

    assert record.to_dataframe().iloc[0, 0] == 0.0
    assert record.e_d_signal[0][0] != record.baseline[0]
