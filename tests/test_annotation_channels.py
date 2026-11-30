"""Readable alias for annotation channel numbers."""

import copy
import pickle

import numpy as np
import pytest

import wfdb


def _annotation(**kwargs):
    return wfdb.Annotation(
        record_name="x",
        extension="atr",
        sample=np.array([10, 20]),
        symbol=["N", "V"],
        **kwargs,
    )


def test_channels_alias_shares_one_array():
    """Both spellings use the same mutable array and one stored field."""
    values = np.array([0, 1])
    annotation = _annotation(channels=values)
    assert annotation.channels is annotation.chan is values
    assert "channels" not in vars(annotation)

    annotation.channels[1] = 2
    assert annotation.chan.tolist() == [0, 2]
    replacement = np.array([1, 0])
    annotation.chan = replacement
    assert annotation.channels is replacement
    annotation.channels = None
    assert annotation.chan is None


def test_constructor_rejects_both_channel_spellings():
    """Two channel arrays cannot be supplied together."""
    with pytest.raises(TypeError, match="both chan and channels"):
        _annotation(chan=np.array([0, 0]), channels=np.array([1, 1]))


@pytest.mark.parametrize(
    ("value", "error"),
    [
        ([0, 1], TypeError),
        (np.array([[0, 1]]), TypeError),
        (np.array(["0", "1"]), TypeError),
        (np.array([True, False]), TypeError),
        (np.array([True, 0], dtype=object), TypeError),
        (np.array([0.5, 1.0]), ValueError),
        (np.array([np.nan, 1.0]), ValueError),
        (np.array([-1, 0]), ValueError),
        (np.array([0, 256]), ValueError),
    ],
)
def test_new_channel_name_rejects_invalid_values(value, error):
    """New assignments are checked without changing legacy chan writes."""
    with pytest.raises(error, match="channels"):
        _annotation(channels=value)

    annotation = _annotation(chan=np.array([0, 0]))
    with pytest.raises(error, match="channels"):
        annotation.channels = value
    assert annotation.chan.tolist() == [0, 0]
    annotation.chan = value
    assert annotation.channels is value


def test_channels_alias_survives_copy_and_pickle():
    """Saved and copied annotations retain one channel field."""
    original = _annotation(channels=np.array([0, 255]))
    for annotation in (
        copy.copy(original),
        copy.deepcopy(original),
        pickle.loads(pickle.dumps(original)),
    ):
        assert annotation.channels is annotation.chan
        assert annotation.channels.tolist() == [0, 255]
        assert "channels" not in vars(annotation)


def test_selected_read_and_write_use_channels_alias(tmp_path):
    """The alias reflects read selection and is used in written annotations."""
    source = wfdb.read_annotations("sample-data/100.atr", stop=1000)
    assert source.channels is source.chan
    assert source.channels.shape == source.sample.shape

    annotation = _annotation(channels=np.array([0, 255]))
    annotation.write(tmp_path / "x.atr")
    result = wfdb.read_annotations(tmp_path / "x.atr")
    assert result.channels.tolist() == [0, 255]
    assert annotation.channels.tolist() == [0, 255]
