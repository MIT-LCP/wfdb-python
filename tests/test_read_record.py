"""Tests for the opt-in record reader with explicit argument names."""

import fsspec
import numpy as np
import pytest

import wfdb
from wfdb.io import record as record_module


def test_uniform_selected_read_matches_rdrecord():
    """An explicit uniform layout retains the legacy selection semantics."""
    path = "sample-data/100"
    actual = wfdb.read_record(path, layout="uniform", start=10, stop=20, channels=[1])
    expected = wfdb.rdrecord(path, sampfrom=10, sampto=20, channels=[1])

    assert isinstance(actual, wfdb.Record)
    assert actual.sig_len == 10
    assert actual.sig_name == ["V5"]
    np.testing.assert_array_equal(actual.p_signal, expected.p_signal)
    assert actual.metadata == expected.metadata


def test_read_record_requires_layout():
    """A caller must choose whether multi-frequency samples are smoothed."""
    with pytest.raises(TypeError, match="required keyword-only argument: 'layout'"):
        wfdb.read_record("sample-data/100")


@pytest.mark.parametrize("reader", [wfdb.read_record, wfdb.read_signals])
def test_signal_alignment_names_the_returned_view(reader):
    """The modern choice maps to the established aligned and raw reads."""
    path = "sample-data/100skew"
    options = {"kind": "digital", "layout": "uniform", "stop": 20}

    def values(result):
        return (
            result.signals.values
            if isinstance(result, wfdb.RecordData)
            else result.d_signal
        )

    default = reader(path, **options)
    aligned = reader(path, signal_alignment="aligned", **options)
    raw = reader(path, signal_alignment="raw", **options)
    legacy_raw = wfdb.rdrecord(path, physical=False, sampto=20, ignore_skew=True)

    np.testing.assert_array_equal(values(default), values(aligned))
    np.testing.assert_array_equal(values(raw), legacy_raw.d_signal)
    assert not np.array_equal(values(aligned), values(raw))

    with pytest.raises(ValueError, match="signal_alignment must be"):
        reader(path, signal_alignment="shifted", **options)
    with pytest.raises(TypeError, match="unexpected keyword argument 'ignore_skew'"):
        reader(path, ignore_skew=True, **options)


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


@pytest.mark.parametrize("reader", [wfdb.read_record, wfdb.read_signals])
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
        layout="uniform",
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
    actual = wfdb.read_record(archive, layout="uniform", stop=10)
    expected = wfdb.rdrecord("sample-data/100", sampto=10)

    np.testing.assert_array_equal(actual.p_signal, expected.p_signal)


@pytest.mark.parametrize("reader", [wfdb.read_record, wfdb.read_signals])
def test_header_filename_is_accepted(reader):
    """New readers accept a header filename as well as a record stem."""
    extra = {"layout": "uniform"}
    actual = reader("sample-data/100.hea", stop=3, **extra)
    expected = reader("sample-data/100", stop=3, **extra)
    values = actual.signals.values if reader is wfdb.read_signals else actual.p_signal
    expected_values = (
        expected.signals.values if reader is wfdb.read_signals else expected.p_signal
    )
    np.testing.assert_array_equal(values, expected_values)


@pytest.mark.parametrize("reader", [wfdb.read_record, wfdb.read_signals])
def test_conflicting_channel_selectors_fail(reader):
    """Named selection must not silently discard index selection."""
    extra = {"layout": "uniform"}
    with pytest.raises(ValueError, match="channels and channel_names"):
        reader("sample-data/100", channels=[0], channel_names=["V5"], **extra)


@pytest.mark.parametrize("reader", [wfdb.read_record, wfdb.read_signals])
@pytest.mark.parametrize(
    ("path", "present", "missing"),
    [
        ("sample-data/100", "MLII", "MISSING"),
        ("sample-data/multi-segment/041s/041s", "I", "MISSING"),
        (
            "sample-data/multi-segment/p000878/p000878-2137-10-26-16-57",
            "PLETH",
            "MISSING",
        ),
    ],
)
def test_unknown_channel_names_are_explicit(reader, path, present, missing):
    """A typo fails before samples are read unless skipping is requested."""
    extra = {"layout": "uniform"}
    with pytest.raises(ValueError, match=f"Unknown channel name.*{missing}"):
        reader(path, channel_names=[present, missing], stop=5, **extra)

    selected = reader(
        path,
        channel_names=[present, missing],
        missing_channels="ignore",
        stop=5,
        **extra,
    )
    names = (
        [signal.name for signal in selected.metadata.signals]
        if reader is wfdb.read_signals
        else selected.sig_name
    )
    assert names == [present]


def test_layout_channel_absent_from_window_is_still_valid():
    """Strict names use the layout header, not selected segment contents."""
    record = wfdb.read_record(
        "sample-data/multi-segment/p000878/p000878-2137-10-26-16-57",
        layout="uniform",
        channel_names=["V"],
        stop=10,
    )
    assert record.sig_name == ["V"]


def test_unknown_name_fails_before_signal_file_is_opened(tmp_path):
    """A missing data file cannot hide an unknown channel-name error."""
    (tmp_path / "r.hea").write_text("r 1 100 2\nmissing.dat 16 200/mV 16 0 0 0 0 I\n")
    with pytest.raises(ValueError, match="Unknown channel name.*II"):
        wfdb.read_record(tmp_path / "r", layout="uniform", channel_names=["II"])


def test_missing_channel_policy_is_validated_before_reading():
    """An invalid policy or name list fails without opening the source."""
    with pytest.raises(ValueError, match="missing_channels"):
        wfdb.read_record("missing", layout="uniform", missing_channels="maybe")
    with pytest.raises(TypeError, match="channel_names"):
        wfdb.read_record("missing", layout="uniform", channel_names="MLII")


@pytest.mark.parametrize("reader", [wfdb.read_record, wfdb.read_signals])
@pytest.mark.parametrize(
    ("selection", "message"),
    [
        ({"channels": [0, 0]}, "channels must not contain duplicates"),
        (
            {"channel_names": ["V5", "V5"]},
            "channel_names must not contain duplicates",
        ),
        ({"channel_names": "V5"}, "channel_names must be"),
        ({"channel_names": []}, "channel_names must not be empty"),
    ],
)
def test_invalid_channel_selection_has_clear_error(reader, selection, message):
    """Bad selectors fail before reaching the legacy reader internals."""
    extra = {"layout": "uniform"}
    with pytest.raises((TypeError, ValueError), match=message):
        reader("sample-data/100", **selection, **extra)


@pytest.mark.parametrize("reader", [wfdb.read_record, wfdb.read_signals])
def test_data_filename_suggests_record_stem(reader):
    """A .dat filename has a useful error before a .dat.hea lookup."""
    extra = {"layout": "uniform"}
    with pytest.raises(ValueError, match="record stem or .hea file"):
        reader("sample-data/100.dat", **extra)


@pytest.mark.parametrize("reader", [wfdb.read_record, wfdb.read_signals])
def test_ignoring_all_missing_names_reports_empty_selection(reader):
    """An optional channel policy cannot silently return no channels."""
    extra = {"layout": "uniform"}
    with pytest.raises(ValueError, match="None of the requested channel names"):
        reader(
            "sample-data/100",
            channel_names=["MISSING"],
            missing_channels="ignore",
            stop=5,
            **extra,
        )


def test_legacy_reader_still_skips_unknown_names():
    """The new default does not change rdrecord's selection behavior."""
    record = wfdb.rdrecord(
        "sample-data/100", channel_names=["MLII", "MISSING"], sampto=5
    )
    assert record.sig_name == ["MLII"]


@pytest.mark.parametrize("reader", [wfdb.read_record, wfdb.read_signals])
def test_warn_empty_is_removed_from_new_readers(reader):
    """The unsupported keyword has the usual Python signature error."""
    extra = {"layout": "uniform"}
    with pytest.raises(TypeError, match="unexpected keyword argument 'warn_empty'"):
        reader("sample-data/100", stop=2, warn_empty=False, **extra)


@pytest.mark.parametrize("reader", [wfdb.read_record, wfdb.read_signals])
@pytest.mark.parametrize(
    "selection",
    [
        {"channels": range(2)},
        {"channels": np.array([0, 1])},
        {"channel_names": np.array(["MLII", "V5"])},
    ],
)
def test_channel_selection_accepts_sequences_and_numpy_arrays(reader, selection):
    """Modern readers accept common array-like channel selectors."""
    extra = {"layout": "uniform"}
    selected = reader("sample-data/100", stop=2, **selection, **extra)
    names = (
        [signal.name for signal in selected.metadata.signals]
        if reader is wfdb.read_signals
        else selected.sig_name
    )
    assert names == ["MLII", "V5"]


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
    actual = wfdb.read_record(path, layout="uniform")
    expected = wfdb.rdrecord(path)

    np.testing.assert_array_equal(actual.p_signal, expected.p_signal)
    with pytest.raises(TypeError, match="unexpected keyword argument 'pn_dir'"):
        wfdb.read_record(path, layout="uniform", pn_dir="mitdb")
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
        wfdb.read_record("missing", **({"layout": "uniform"} | options))


@pytest.mark.parametrize(
    ("reader", "extra"),
    [
        (wfdb.read_record, {"layout": "uniform"}),
        (wfdb.read_signals, {"layout": "uniform"}),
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
    with pytest.raises(ValueError, match="stop must not exceed the record length"):
        reader("sample-data/100", stop=650001, **extra)


def test_all_arguments_forward_to_reader(monkeypatch):
    """Every new keyword reaches the matching internal reader option."""
    calls = []
    result = object()

    def fake_reader(*args, **kwargs):
        calls.append((args, kwargs))
        return result

    monkeypatch.setattr(record_module, "_read_record_with_channel_policy", fake_reader)
    actual = wfdb.read_record(
        "100",
        start=1,
        stop=3,
        channels=None,
        kind="digital",
        layout="expanded",
        combine_segments=False,
        signal_alignment="raw",
        resolution=32,
        force_channels=False,
        channel_names=["ECG"],
        missing_channels="ignore",
    )

    assert actual is result
    assert calls == [
        (
            (),
            {
                "record_name": "100",
                "sampfrom": 1,
                "sampto": 3,
                "channels": None,
                "physical": False,
                "pn_dir": None,
                "m2s": False,
                "smooth_frames": False,
                "ignore_skew": True,
                "return_res": 32,
                "force_channels": False,
                "channel_names": ["ECG"],
                "warn_empty": False,
                "missing_channels": "ignore",
            },
        )
    ]

    wfdb.read_record("100", layout="uniform", channels=[0], start=1, stop=3)
    assert calls[-1][1]["channels"] == [0]
    assert calls[-1][1]["channel_names"] is None
