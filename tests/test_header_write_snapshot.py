"""Header writing uses one current per-channel view."""

import pytest

import wfdb


def test_header_write_uses_in_place_channel_edits(tmp_path):
    """Current list edits, including file grouping, reach the written header."""
    record = wfdb.rdheader("sample-data/100")
    record.record_name = "copy"
    record.file_name[0] = "a.dat"
    record.file_name[1] = "b.dat"
    record.fmt[1] = "16"
    record.byte_offset = [None, 4]
    record.skew = [None, 2]

    record.wrheader(write_dir=str(tmp_path))

    signals = wfdb.read_header(tmp_path / "copy").signals
    assert [(signal.file_name, signal.format) for signal in signals] == [
        ("a.dat", "212"),
        ("b.dat", "16"),
    ]
    assert [signal.byte_offset for signal in signals] == [None, 4]
    assert [signal.skew for signal in signals] == [None, 2]


@pytest.mark.parametrize(
    ("field", "values", "message"),
    [
        ("fmt", ["212", "16"], "same fmt"),
        ("byte_offset", [0, 4], "same byte offset"),
    ],
)
def test_header_write_rejects_incoherent_storage(tmp_path, field, values, message):
    """A shared signal file must have one format and byte offset."""
    record = wfdb.rdheader("sample-data/100")
    record.record_name = "copy"
    setattr(record, field, values)

    with pytest.raises(ValueError, match=message):
        record.wrheader(write_dir=str(tmp_path))
    assert not (tmp_path / "copy.hea").exists()


def test_uniform_header_ignores_expanded_only_field(tmp_path):
    """A uniform header does not inspect samples per frame."""
    record = wfdb.rdheader("sample-data/100")
    record.record_name = "copy"
    record.samps_per_frame = [2]

    record.wrheader(write_dir=str(tmp_path), expanded=False)

    assert all(
        signal.samples_per_frame == 1
        for signal in wfdb.read_header(tmp_path / "copy").signals
    )
    assert "x2" not in (tmp_path / "copy.hea").read_text()


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("units", "mV"),
        ("adc_gain", 200.0),
        ("baseline", 0),
        ("adc_gain", (200.0, 200.0)),
    ],
)
def test_non_list_channel_field_keeps_type_error(tmp_path, field, value):
    """Per-channel fields must be lists, including when scalar or tuple."""
    record = wfdb.rdheader("sample-data/100")
    record.record_name = "copy"
    setattr(record, field, value)

    with pytest.raises(TypeError, match=rf"Field `{field}` must be a list"):
        record.wrheader(write_dir=str(tmp_path))
    assert not (tmp_path / "copy.hea").exists()
