"""Legacy Record behavior when physical and digital arrays coexist."""

import pytest

import wfdb


@pytest.mark.parametrize(
    ("path", "expanded", "channel", "physical_value"),
    [
        ("sample-data/100", False, 0, 0.0),
        ("sample-data/mixedsignals", True, 5, 0.5),
    ],
)
def test_write_uses_existing_digital_until_refreshed(
    tmp_path, path, expanded, channel, physical_value
):
    """Writing chooses digital values, even after physical values change."""
    record = wfdb.rdrecord(path, sampto=8, smooth_frames=not expanded)
    digital_field = "e_d_signal" if expanded else "d_signal"
    physical_field = "e_p_signal" if expanded else "p_signal"
    setattr(record, digital_field, record.adc(expanded=expanded))

    physical = getattr(record, physical_field)
    digital = getattr(record, digital_field)
    if expanded:
        old_digital = digital[channel][0]
        physical[channel][0] = physical_value
    else:
        old_digital = digital[0, channel]
        physical[0, channel] = physical_value
        assert record.to_dataframe().iloc[0, channel] == physical_value

    stale_dir = tmp_path / "stale"
    stale_dir.mkdir()
    record.wrsamp(expanded=expanded, write_dir=str(stale_dir))
    stale = wfdb.rdrecord(
        str(stale_dir / record.record_name),
        physical=False,
        smooth_frames=not expanded,
    )
    stale_values = getattr(stale, digital_field)
    written_old = stale_values[channel][0] if expanded else stale_values[0, channel]
    assert written_old == old_digital

    record.set_d_features(do_adc=True, expanded=expanded)
    refreshed = getattr(record, digital_field)
    new_digital = refreshed[channel][0] if expanded else refreshed[0, channel]
    assert new_digital != old_digital

    fresh_dir = tmp_path / "fresh"
    fresh_dir.mkdir()
    record.wrsamp(expanded=expanded, write_dir=str(fresh_dir))
    fresh = wfdb.rdrecord(
        str(fresh_dir / record.record_name),
        physical=False,
        smooth_frames=not expanded,
    )
    fresh_values = getattr(fresh, digital_field)
    written_new = fresh_values[channel][0] if expanded else fresh_values[0, channel]
    assert written_new == new_digital


def test_dataframe_prefers_expanded_physical_over_expanded_digital():
    """A DataFrame uses the physical expanded array when both are loaded."""
    record = wfdb.rdrecord("sample-data/100", sampto=4, smooth_frames=False)
    record.e_d_signal = record.adc(expanded=True)
    record.e_p_signal[0][0] = 0.0

    assert record.to_dataframe().iloc[0, 0] == 0.0
    assert record.e_d_signal[0][0] != record.baseline[0]
