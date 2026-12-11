"""Channel defaults are calculated from the current grouped view."""

import pytest

import wfdb


def test_defaults_follow_in_place_format_and_frame_edits(tmp_path):
    """File groups and resolution use the current channel lists."""
    record = wfdb.Record(
        record_name="manual",
        n_sig=3,
        fs=100,
        sig_len=4,
        fmt=["16", "16", "80"],
        samps_per_frame=[1, 1, 1],
        adc_gain=[200.0] * 3,
        baseline=[0] * 3,
        units=["mV"] * 3,
        init_value=[0] * 3,
        checksum=[0] * 3,
        sig_name=["I", "II", "III"],
    )
    record.fmt[1] = "80"
    record.samps_per_frame[2] = 2

    record.set_defaults()

    assert record.file_name == ["manual_1.dat", "manual_2.dat", "manual_2.dat"]
    assert record.adc_res == [16, 8, 8]
    assert record.adc_zero == [0, 0, 0]
    assert record.block_size == [0, 0, 0]
    record.wrheader(write_dir=str(tmp_path))
    header = wfdb.read_header(tmp_path / "manual")
    assert [signal.file_name for signal in header.signals] == record.file_name
    assert [signal.format for signal in header.signals] == record.fmt


def test_existing_lists_remain_the_mutable_owner():
    """Defaults fill missing lists without replacing supplied field lists."""
    names = ["a.dat", "b.dat"]
    resolution = [None, 12]
    record = wfdb.Record(
        record_name="manual",
        n_sig=2,
        fs=100,
        sig_len=4,
        file_name=names,
        fmt=["16", "80"],
        adc_res=resolution,
    )

    record.set_defaults()

    assert record.file_name is names
    assert record.adc_res is resolution
    assert record.adc_res == [None, 12]


def test_direct_set_default_uses_current_channel_fields():
    """The public single-field setter shares the current default rules."""
    record = wfdb.Record(record_name="manual", n_sig=2, fmt=["16", "80"])

    record._set_default("file_name")
    record._set_default("adc_res")
    record._set_default("adc_zero")

    assert record.file_name == ["manual_1.dat", "manual_2.dat"]
    assert record.adc_res == [16, 8]
    assert record.adc_zero == [0, 0]


def test_direct_set_default_ignores_multisegment_only_field():
    """The public setter leaves n_seg absent on a single-segment Record."""
    record = wfdb.Record(record_name="manual", n_sig=1)

    record._set_default("n_seg")

    assert not hasattr(record, "n_seg")


def test_invalid_channel_list_fails_before_defaults_mutate_record():
    """A partial list does not leave a half-defaulted Record."""
    record = wfdb.Record(record_name="manual", n_sig=2, fmt=["16"])

    with pytest.raises(ValueError, match="fmt must have 2 channel entries"):
        record.set_defaults()

    assert record.file_name is None
    assert record.adc_res is None
