"""The 6.0 record reader returns one selected RecordData view."""

import numpy as np
import pytest

import wfdb


@pytest.mark.parametrize("kind", ["physical", "digital"])
@pytest.mark.parametrize("layout", ["uniform", "expanded"])
def test_read_record_matches_legacy_values(kind, layout):
    """The new result keeps the values selected by the legacy reader."""
    path = "sample-data/mixedsignals"
    data = wfdb.read_record(
        path,
        start=10,
        stop=20,
        channels=[3, 0],
        kind=kind,
        layout=layout,
    )
    old = wfdb.rdrecord(
        path,
        sampfrom=10,
        sampto=20,
        channels=[3, 0],
        physical=kind == "physical",
        smooth_frames=layout == "uniform",
    )
    assert type(data) is wfdb.RecordData
    assert data.metadata.n_frames == 10
    assert [channel.logical.name for channel in data.metadata.channels] == [
        "ABP",
        "II",
    ]
    field = (
        ("p_signal" if kind == "physical" else "d_signal")
        if layout == "uniform"
        else ("e_p_signal" if kind == "physical" else "e_d_signal")
    )
    expected = getattr(old, field)
    values = data.signals.values
    if layout == "uniform":
        np.testing.assert_array_equal(values, expected)
    else:
        for actual_channel, old_channel in zip(values, expected):
            np.testing.assert_array_equal(actual_channel, old_channel)


def test_read_record_always_returns_record_data_for_multi_segment():
    """The segment reader owns the uncombined result type."""
    path = "sample-data/multi-segment/041s/041s"
    data = wfdb.read_record(
        path, start=900, stop=1100, kind="digital", layout="uniform"
    )
    segments = wfdb.read_segments(
        path, start=900, stop=1100, kind="digital", layout="uniform"
    )
    assert type(data) is wfdb.RecordData
    assert type(segments) is wfdb.SegmentedRecordData
    assert data.metadata.n_frames == 200
    assert data.source_segments


def test_read_record_requires_layout():
    """The caller must choose uniform or expanded samples."""
    with pytest.raises(TypeError, match="required keyword-only argument: 'layout'"):
        wfdb.read_record("sample-data/100")


@pytest.mark.parametrize("value", [False, None])
def test_read_record_rejects_uncombined_segment_option(value):
    """An old uncombined segment option names both replacements."""
    with pytest.raises(TypeError, match="read_segments.*rdrecord"):
        wfdb.read_record("sample-data/100", layout="uniform", combine_segments=value)


def test_read_record_rejects_combined_segment_option():
    """The old combined default tells callers to omit the argument."""
    with pytest.raises(TypeError, match="remove the argument.*always combines"):
        wfdb.read_record("sample-data/100", layout="uniform", combine_segments=True)


def test_read_record_removed_option_is_clear_in_signature():
    """The migration-only option does not look like a useful default."""
    import inspect

    signature = str(inspect.signature(wfdb.read_record))
    assert "combine_segments=<removed in 6.0>" in signature


def test_signal_alignment_names_the_returned_view():
    """Aligned and raw reads retain their established sample positions."""
    path = "sample-data/100skew"
    options = {"kind": "digital", "layout": "uniform", "stop": 20}
    aligned = wfdb.read_record(path, signal_alignment="aligned", **options)
    raw = wfdb.read_record(path, signal_alignment="raw", **options)
    old_raw = wfdb.rdrecord(path, physical=False, sampto=20, ignore_skew=True)
    np.testing.assert_array_equal(raw.signals.values, old_raw.d_signal)
    assert not np.array_equal(aligned.signals.values, raw.signals.values)


def test_header_filename_and_named_selection():
    """Header paths and channel names use the modern selection rules."""
    data = wfdb.read_record(
        "sample-data/100.hea",
        layout="uniform",
        stop=3,
        channel_names=["V5", "MISSING"],
        missing_channels="ignore",
    )
    assert [channel.logical.name for channel in data.metadata.channels] == ["V5"]
    assert data.signals.values.shape == (3, 1)


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"kind": "analog"}, "kind must be"),
        ({"layout": "flat"}, "layout must be"),
        ({"resolution": True}, "resolution must be"),
        ({"kind": "physical", "resolution": 8}, "physical values"),
        ({"channel_names": "V5"}, "channel_names must be"),
        ({"channels": [0, 0]}, "channels must not contain duplicates"),
    ],
)
def test_invalid_options_fail_before_reading(options, message):
    """Invalid modern options fail before any source is opened."""
    with pytest.raises((TypeError, ValueError), match=message):
        wfdb.read_record("missing", **({"layout": "uniform"} | options))


def test_read_record_rejects_pn_dir():
    """Modern reads require a complete path or URI."""
    with pytest.raises(TypeError, match="pn_dir"):
        wfdb.read_record("sample-data/100", layout="uniform", pn_dir="mitdb")
