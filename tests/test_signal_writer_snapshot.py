"""The data writer uses the channel view already written to the header."""

import numpy as np
import pytest

import wfdb


@pytest.mark.parametrize("expanded", [False, True])
def test_data_write_uses_header_format_snapshot(tmp_path, monkeypatch, expanded):
    """An intervening list edit cannot change the encoded format."""
    record = wfdb.rdrecord(
        "sample-data/100", sampto=8, physical=False, smooth_frames=not expanded
    )
    expected = record.e_d_signal if expanded else record.d_signal.copy()
    original_write_header = record._write_checked_header

    def edit_after_header(*args):
        snapshot = original_write_header(*args)
        record.fmt[0] = "80"
        return snapshot

    monkeypatch.setattr(record, "_write_checked_header", edit_after_header)
    record.wrsamp(expanded=expanded, write_dir=str(tmp_path))

    written = wfdb.rdrecord(
        str(tmp_path / "100"), physical=False, smooth_frames=not expanded
    )
    if expanded:
        for actual, source in zip(written.e_d_signal, expected):
            np.testing.assert_array_equal(actual, source)
    else:
        np.testing.assert_array_equal(written.d_signal, expected)
    assert wfdb.rdheader(str(tmp_path / "100")).fmt[0] == "212"


def test_expanded_data_write_uses_header_frame_size_snapshot(tmp_path, monkeypatch):
    """A later frame-size edit cannot invalidate the already written header."""
    record = wfdb.rdrecord(
        "sample-data/100", sampto=8, physical=False, smooth_frames=False
    )
    expected = [values.copy() for values in record.e_d_signal]
    original_write_header = record._write_checked_header

    def edit_after_header(*args):
        snapshot = original_write_header(*args)
        record.samps_per_frame[0] = 2
        return snapshot

    monkeypatch.setattr(record, "_write_checked_header", edit_after_header)
    record.wrsamp(expanded=True, write_dir=str(tmp_path))

    written = wfdb.rdrecord(str(tmp_path / "100"), physical=False, smooth_frames=False)
    for actual, source in zip(written.e_d_signal, expected):
        np.testing.assert_array_equal(actual, source)
    assert wfdb.rdheader(str(tmp_path / "100")).samps_per_frame == [1, 1]


def test_expanded_write_does_not_fill_omitted_frame_size_in_record(tmp_path):
    """Writing does not mutate an optional channel field in place."""
    record = wfdb.rdrecord(
        "sample-data/100", sampto=8, physical=False, smooth_frames=False
    )
    record.samps_per_frame[0] = None

    record.wrsamp(expanded=True, write_dir=str(tmp_path))

    assert record.samps_per_frame == [None, 1]
