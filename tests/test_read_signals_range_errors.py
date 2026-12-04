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
    with pytest.raises(ValueError, match="stop must be greater than start") as error:
        reader(path, layout="uniform", start=length)
    assert "sampto" not in str(error.value)
    with pytest.raises(ValueError, match="stop must be shorter") as error:
        reader(path, layout="uniform", stop=length + 1)
    assert "sampto" not in str(error.value)
