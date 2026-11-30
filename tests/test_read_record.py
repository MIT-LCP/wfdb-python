"""Tests for the opt-in record reader with explicit argument names."""

import fsspec
import numpy as np
import pytest

import wfdb
from wfdb.io import record as record_module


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


@pytest.mark.parametrize("reader", [wfdb.read_record, wfdb.read_signal_values])
@pytest.mark.parametrize("layout", ["uniform", "expanded"])
def test_digital_resolution_too_narrow_raises_value_error(reader, layout):
    """Callers can catch an unsupported digital resolution specifically."""
    with pytest.raises(ValueError, match="Cannot convert digital samples"):
        reader(
            "sample-data/100",
            kind="digital",
            layout=layout,
            resolution=8,
            stop=10,
        )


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


@pytest.mark.parametrize("reader", [wfdb.read_record, wfdb.read_signal_values])
def test_header_filename_is_accepted(reader):
    """New readers accept a header filename as well as a record stem."""
    extra = {"layout": "uniform"} if reader is wfdb.read_signal_values else {}
    actual = reader("sample-data/100.hea", stop=3, **extra)
    expected = reader("sample-data/100", stop=3, **extra)
    values = actual.signals.values if extra else actual.p_signal
    expected_values = expected.signals.values if extra else expected.p_signal
    np.testing.assert_array_equal(values, expected_values)


@pytest.mark.parametrize("reader", [wfdb.read_record, wfdb.read_signal_values])
def test_conflicting_channel_selectors_fail(reader):
    """Named selection must not silently discard index selection."""
    extra = {"layout": "uniform"} if reader is wfdb.read_signal_values else {}
    with pytest.raises(ValueError, match="channels and channel_names"):
        reader("sample-data/100", channels=[0], channel_names=["V5"], **extra)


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


@pytest.mark.parametrize(
    ("reader", "extra"),
    [
        (wfdb.read_record, {}),
        (wfdb.read_signal_values, {"layout": "uniform"}),
    ],
)
def test_range_errors_use_new_argument_names(reader, extra):
    """A caller of either new reader sees start and stop in range errors."""
    with pytest.raises(ValueError, match="stop must be greater than start"):
        reader("missing", start=10, stop=5, **extra)
    with pytest.raises(ValueError, match="start must be a non-negative integer"):
        reader("missing", start=-1, **extra)
    with pytest.raises(TypeError, match="stop must be an integer"):
        reader("missing", stop="five", **extra)
    with pytest.raises(ValueError, match="stop must be shorter than"):
        reader("sample-data/100", stop=650001, **extra)


def test_all_arguments_forward_to_legacy_reader(monkeypatch):
    """Every new keyword reaches the matching existing reader option."""
    calls = []
    result = object()

    def fake_rdrecord(*args, **kwargs):
        calls.append((args, kwargs))
        return result

    monkeypatch.setattr(record_module, "rdrecord", fake_rdrecord)
    actual = wfdb.read_record(
        "100",
        start=1,
        stop=3,
        channels=None,
        kind="digital",
        layout="expanded",
        pn_dir="demo/1.0",
        combine_segments=False,
        ignore_skew=True,
        resolution=32,
        force_channels=False,
        channel_names=["ECG"],
        warn_empty=True,
    )

    assert actual is result
    assert calls == [
        (
            ("100",),
            {
                "sampfrom": 1,
                "sampto": 3,
                "channels": None,
                "physical": False,
                "pn_dir": "demo/1.0",
                "m2s": False,
                "smooth_frames": False,
                "ignore_skew": True,
                "return_res": 32,
                "force_channels": False,
                "channel_names": ["ECG"],
                "warn_empty": True,
            },
        )
    ]
