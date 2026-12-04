"""Modern readers should name their public frame-range arguments in errors."""

import pytest

import wfdb


@pytest.mark.parametrize(
    ("path", "length"),
    [
        ("sample-data/100", 650000),
        ("sample-data/multi-segment/fixed1/v102s", 225000),
    ],
)
@pytest.mark.parametrize("reader", [wfdb.read_signals, wfdb.read_record])
def test_invalid_window_names_start_and_stop(path, length, reader):
    """Single- and multi-segment errors use the same modern names."""
    with pytest.raises(
        ValueError, match="start must be shorter than the record length"
    ) as error:
        reader(path, layout="uniform", start=length)
    assert "sampto" not in str(error.value)
    with pytest.raises(
        ValueError, match="stop must not exceed the record length"
    ) as error:
        reader(path, layout="uniform", stop=length + 1)
    assert "sampto" not in str(error.value)


@pytest.mark.parametrize(
    "reader", [wfdb.read_signals, wfdb.read_record, wfdb.read_segments]
)
def test_multi_segment_readers_share_range_wording(reader):
    """All three modern multi-segment readers report the same bounds."""
    path = "sample-data/multi-segment/fixed1/v102s"
    with pytest.raises(
        ValueError, match="start must be shorter than the record length"
    ):
        reader(path, layout="uniform", start=225000)
    with pytest.raises(ValueError, match="stop must not exceed the record length"):
        reader(path, layout="uniform", stop=225001)
