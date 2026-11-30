"""Tests for the opt-in record reader with explicit argument names."""

import fsspec
import numpy as np
import pytest

import wfdb


def test_default_and_selected_read_match_rdrecord():
    """The new reader keeps the legacy default and selection semantics."""
    path = "sample-data/100"
    actual = wfdb.read_record(path, start=10, stop=20, channels=[1])
    expected = wfdb.rdrecord(path, sampfrom=10, sampto=20, channels=[1])

    assert isinstance(actual, wfdb.Record)
    assert actual.sig_len == 10
    assert actual.sig_name == ["V5"]
    np.testing.assert_array_equal(actual.p_signal, expected.p_signal)
    assert actual.metadata == expected.metadata


def test_digital_expanded_read_matches_rdrecord():
    """Kind, layout, and resolution map to the existing digital read."""
    path = "sample-data/mixedsignals"
    actual = wfdb.read_record(
        path,
        start=10,
        stop=20,
        channels=[0, 3],
        kind="digital",
        layout="expanded",
        resolution=32,
    )
    expected = wfdb.rdrecord(
        path,
        sampfrom=10,
        sampto=20,
        channels=[0, 3],
        physical=False,
        smooth_frames=False,
        return_res=32,
    )

    assert isinstance(actual, wfdb.Record)
    assert actual.e_p_signal is None
    assert actual.e_d_signal is not None
    assert actual.sig_len == 10
    assert actual.samps_per_frame == [4, 2]
    for values, old_values in zip(actual.e_d_signal, expected.e_d_signal):
        np.testing.assert_array_equal(values, old_values)


@pytest.mark.parametrize("combine_segments", [True, False])
def test_multi_segment_return_type_and_selection(combine_segments):
    """Combining produces a Record; preserving segments produces a MultiRecord."""
    path = "sample-data/multi-segment/041s/041s"
    actual = wfdb.read_record(
        path,
        start=900,
        stop=1100,
        kind="digital",
        combine_segments=combine_segments,
    )
    expected = wfdb.rdrecord(
        path,
        sampfrom=900,
        sampto=1100,
        physical=False,
        m2s=combine_segments,
    )

    assert type(actual) is type(expected)
    assert actual.sig_len == expected.sig_len == 200
    if combine_segments:
        assert isinstance(actual, wfdb.Record)
        np.testing.assert_array_equal(actual.d_signal, expected.d_signal)
        assert actual.source_segments == expected.source_segments
    else:
        assert isinstance(actual, wfdb.MultiRecord)
        assert actual.seg_name == expected.seg_name
        for segment, old_segment in zip(actual.segments, expected.segments):
            np.testing.assert_array_equal(segment.d_signal, old_segment.d_signal)


def test_local_archive_path(tmp_path):
    """A local archive path reads the same values as its source record."""
    from wfdb.io.archive import create_archive

    archive = tmp_path / "100.wfdb"
    create_archive(["sample-data/100.hea", "sample-data/100.dat"], archive)
    actual = wfdb.read_record(archive, stop=10)
    expected = wfdb.rdrecord("sample-data/100", sampto=10)

    np.testing.assert_array_equal(actual.p_signal, expected.p_signal)


def test_memory_uri_source(tmp_path):
    """A cloud URI in path reads a record without pn_dir."""
    directory = f"memory://read-record-{tmp_path.name}"
    wfdb.wrsamp(
        "copy",
        fs=100,
        units=["mV"],
        sig_name=["I"],
        p_signal=np.array([[0.0], [0.1], [0.2]]),
        fmt=["16"],
        write_dir=directory,
    )
    path = f"{directory}/copy"
    actual = wfdb.read_record(path)
    expected = wfdb.rdrecord(path)

    np.testing.assert_array_equal(actual.p_signal, expected.p_signal)
    with pytest.raises(ValueError, match="pn_dir cannot be used with a URI"):
        wfdb.read_record(path, pn_dir="mitdb")
    fsspec.filesystem("memory").rm(directory, recursive=True)


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"kind": "analog"}, "kind must be"),
        ({"layout": "flat"}, "layout must be"),
        ({"resolution": True}, "resolution must be"),
        ({"kind": "physical", "resolution": 8}, "physical values"),
    ],
)
def test_invalid_representation_options_fail_early(options, message):
    """Invalid new options fail before the source is opened."""
    with pytest.raises(ValueError, match=message):
        wfdb.read_record("missing", **options)
