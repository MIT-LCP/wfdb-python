"""Tests for writing the current values of a single-segment Record."""

import fsspec
import numpy as np
import pytest

import wfdb
from tests._legacy_reader import read_mutable_record
from wfdb.io import _header


def test_write_uses_current_in_place_channel_edits(tmp_path):
    """Each write sees the current legacy channel fields without cached state."""
    source = read_mutable_record(
        "sample-data/100", layout="uniform", stop=4, kind="digital"
    )
    source.signal_names[0] = "Edited"
    first = tmp_path / "first"
    source.write(first)
    source.sig_name[0] = "Later"
    second = tmp_path / "second"
    source.write(second)

    assert wfdb.read_header(first).signals[0].name == "Edited"
    assert wfdb.read_header(second).signals[0].name == "Later"
    assert source.sig_name[0] == "Later"


def test_write_accepts_numpy_and_tuple_channel_fields(tmp_path):
    """The write boundary accepts aligned sequences and keeps the source type."""
    source = read_mutable_record(
        "sample-data/100", layout="uniform", stop=4, kind="digital"
    )
    source.adc_gain = np.array(source.adc_gain)
    source.sig_name = tuple(source.sig_name)

    path = tmp_path / "copy"
    source.write(path)

    result = read_mutable_record(path, layout="uniform", kind="digital")
    np.testing.assert_array_equal(result.d_signal, source.d_signal)
    np.testing.assert_array_equal(result.adc_gain, source.adc_gain)
    assert result.sig_name == list(source.sig_name)
    assert isinstance(source.adc_gain, np.ndarray)
    assert isinstance(source.sig_name, tuple)


def test_expanded_write_uses_default_one_sample_per_frame(tmp_path):
    """The data writer keeps the header's omitted per-channel default."""
    source = wfdb.Record(
        fs=100,
        n_sig=2,
        sig_len=3,
        sig_name=["I", "II"],
        units=["mV", "mV"],
        fmt=["16", "16"],
        adc_gain=[200, 200],
        baseline=[0, 0],
        samps_per_frame=[None, 2],
        e_d_signal=[np.array([0, 1, 2]), np.array([0, 1, 2, 3, 4, 5])],
    )
    path = tmp_path / "copy"

    wfdb.write_record(path, source)

    result = read_mutable_record(path, kind="digital", layout="expanded")
    for actual, expected in zip(result.e_d_signal, source.e_d_signal):
        np.testing.assert_array_equal(actual, expected)
    assert source.samps_per_frame == [None, 2]


def test_digital_round_trip_renames_files_and_preserves_source(tmp_path):
    """A selected digital read writes under the destination stem."""
    source = read_mutable_record(
        "sample-data/100", layout="uniform", stop=100, kind="digital"
    )
    old_files = source.file_name.copy()
    old_checksum = source.checksum.copy()
    old_values = source.d_signal.copy()
    path = tmp_path / "copy"

    assert wfdb.write_record(path, source) is None

    result = read_mutable_record(path, layout="uniform", kind="digital")
    np.testing.assert_array_equal(result.d_signal, old_values)
    assert result.file_name == ["copy.dat", "copy.dat"]
    assert result.sig_name == source.sig_name
    assert result.fs == source.fs
    assert source.record_name == "100"
    assert source.file_name == old_files
    assert source.checksum == old_checksum
    np.testing.assert_array_equal(source.d_signal, old_values)


def test_record_write_method_selects_loaded_form(tmp_path):
    """The method accepts a destination and writes the requested signal form."""
    source = read_mutable_record(
        "sample-data/100", layout="uniform", stop=10, kind="digital"
    )
    source.p_signal = source.dac()
    path = tmp_path / "copy"

    with pytest.raises(ValueError, match="Multiple signal forms"):
        source.write(path)
    assert source.write(path, kind="digital") is None

    result = read_mutable_record(path, layout="uniform", kind="digital")
    np.testing.assert_array_equal(result.d_signal, source.d_signal)
    assert source.record_name == "100"
    assert source.file_name == ["100.dat", "100.dat"]


def test_physical_round_trip(tmp_path):
    """A physical read can be written and read within its quantization."""
    source = read_mutable_record("sample-data/100", layout="uniform", stop=100)
    path = tmp_path / "copy"
    wfdb.write_record(path, source)
    result = read_mutable_record(path, layout="uniform")
    np.testing.assert_allclose(
        result.p_signal,
        source.p_signal,
        atol=1 / min(source.adc_gain),
        rtol=0,
    )
    assert source.d_signal is None


def test_physical_record_built_in_code(tmp_path):
    """The new writer fills calibration and header defaults when needed."""
    source = wfdb.Record(
        record_name="x",
        fs=100,
        n_sig=1,
        sig_len=3,
        sig_name=["I"],
        units=["mV"],
        p_signal=np.array([[0.0], [0.1], [0.2]]),
    )
    path = tmp_path / "x"
    wfdb.write_record(path, source)
    result = read_mutable_record(path, layout="uniform")
    np.testing.assert_allclose(result.p_signal, source.p_signal, atol=0.01, rtol=0)
    assert source.fmt is None
    assert source.adc_gain is None
    assert source.baseline is None
    assert source.file_name is None


def test_physical_record_with_calibration_gets_header_defaults(tmp_path):
    """A manually calibrated record does not need every header field filled."""
    source = wfdb.Record(
        record_name="x",
        fs=100,
        n_sig=1,
        sig_len=3,
        sig_name=["I"],
        units=["mV"],
        fmt=["16"],
        adc_gain=[200.0],
        baseline=[0],
        p_signal=np.array([[0.0], [0.1], [0.2]]),
    )
    path = tmp_path / "x"
    wfdb.write_record(path, source)
    result = read_mutable_record(path, layout="uniform")
    np.testing.assert_array_equal(result.p_signal, source.p_signal)
    assert source.block_size is None


def test_source_byte_offset_is_not_written_to_new_file(tmp_path):
    """A copied signal file starts at byte zero regardless of its source offset."""
    source = read_mutable_record(
        "sample-data/a103l", layout="uniform", kind="digital", stop=100
    )
    assert source.byte_offset is not None
    path = tmp_path / "copy"
    wfdb.write_record(path, source)
    result = read_mutable_record(path, layout="uniform", kind="digital")
    np.testing.assert_array_equal(result.d_signal, source.d_signal)
    assert result.byte_offset is None or all(
        offset in (None, 0) for offset in result.byte_offset
    )
    assert source.byte_offset is not None


def test_expanded_digital_round_trip_preserves_file_groups(tmp_path):
    """Expanded samples and multiple source signal files retain their grouping."""
    source = read_mutable_record(
        "sample-data/mixedsignals", stop=10, kind="digital", layout="expanded"
    )
    path = tmp_path / "copy"
    wfdb.write_record(path, source)
    result = read_mutable_record(path, kind="digital", layout="expanded")
    for actual, expected in zip(result.e_d_signal, source.e_d_signal):
        np.testing.assert_array_equal(actual, expected)
    assert result.file_name == [
        "copy_0.dat",
        "copy_0.dat",
        "copy_0.dat",
        "copy_1.dat",
        "copy_1.dat",
        "copy_2.dat",
    ]
    assert source.file_name[0] == "mixedsignals_e.dat"


def test_loaded_forms_need_an_unambiguous_selection(tmp_path):
    """The writer does not silently choose among loaded signal arrays."""
    source = read_mutable_record(
        "sample-data/100", layout="uniform", stop=20, kind="digital"
    )
    source.p_signal = source.dac() + 0.1
    path = tmp_path / "copy"
    with pytest.raises(ValueError, match="Multiple signal forms"):
        wfdb.write_record(path, source)

    wfdb.write_record(path, source, kind="digital")
    digital = read_mutable_record(
        path, layout="uniform", kind="digital"
    ).d_signal.copy()
    np.testing.assert_array_equal(digital, source.d_signal)

    wfdb.write_record(path, source, kind="physical")
    physical = read_mutable_record(path, layout="uniform", kind="digital").d_signal
    assert np.any(physical != digital)
    assert source.p_signal is not None
    np.testing.assert_array_equal(source.d_signal, digital)


def test_both_layouts_require_layout(tmp_path):
    """The requested kind alone cannot choose a loaded layout."""
    source = read_mutable_record(
        "sample-data/mixedsignals", stop=10, kind="physical", layout="expanded"
    )
    source.p_signal = read_mutable_record(
        "sample-data/mixedsignals", layout="uniform", stop=10, kind="physical"
    ).p_signal
    with pytest.raises(ValueError, match="Multiple signal forms"):
        wfdb.write_record(tmp_path / "copy", source, kind="physical")


def test_flattened_selection_writes_current_view(tmp_path):
    """A combined multi-segment selection is written as one Record."""
    source = read_mutable_record(
        "sample-data/multi-segment/041s/041s",
        layout="uniform",
        start=900,
        stop=1100,
        kind="digital",
    )
    assert source.source_segments is not None
    path = tmp_path / "copy"
    wfdb.write_record(path, source)
    result = read_mutable_record(path, layout="uniform", kind="digital")
    assert type(result) is wfdb.Record
    np.testing.assert_array_equal(result.d_signal, source.d_signal)
    assert source.source_segments is not None


def test_local_archive_round_trip(tmp_path):
    """The output path may select a local WFDB archive."""
    source = read_mutable_record(
        "sample-data/100", layout="uniform", stop=10, kind="digital"
    )
    path = tmp_path / "copy.wfdb"
    wfdb.write_record(path, source)
    result = read_mutable_record(path, layout="uniform", kind="digital")
    np.testing.assert_array_equal(result.d_signal, source.d_signal)
    assert not (tmp_path / "copy.hea").exists()


@pytest.mark.parametrize("path", ["memory://write-record/copy", "memory://copy"])
def test_memory_uri_round_trip(path):
    """A cloud record stem uses the existing staged writer."""
    source = read_mutable_record(
        "sample-data/100", layout="uniform", stop=10, kind="digital"
    )
    memory = fsspec.filesystem("memory")
    try:
        wfdb.write_record(path, source)
        result = read_mutable_record(path, layout="uniform", kind="digital")
        np.testing.assert_array_equal(result.d_signal, source.d_signal)
    finally:
        for suffix in (".hea", ".dat"):
            if memory.exists(path + suffix):
                memory.rm(path + suffix)


def test_invalid_record_and_destinations(tmp_path):
    """Unsupported inputs fail before creating files."""
    source = read_mutable_record(
        "sample-data/100", layout="uniform", stop=10, kind="digital"
    )
    multi = read_mutable_record(
        "sample-data/multi-segment/041s/041s",
        layout="uniform",
        combine_segments=False,
        kind="digital",
    )
    with pytest.raises(TypeError, match="read_segments.*write_segments"):
        wfdb.write_record(tmp_path / "copy", multi)
    segments = wfdb.read_segments(
        "sample-data/multi-segment/041s/041s", layout="uniform", stop=10
    )
    with pytest.raises(TypeError, match="use write_segments"):
        wfdb.write_record(tmp_path / "copy", segments)
    with pytest.raises(TypeError, match="record must be a Record"):
        wfdb.write_record(tmp_path / "copy", object())
    with pytest.raises(ValueError, match="record stem"):
        wfdb.write_record(tmp_path / "copy.hea", source)
    with pytest.raises(ValueError, match="physionet://"):
        wfdb.write_record("physionet://mitdb/1.0.0/copy", source)
    with pytest.raises(ValueError, match="cloud storage"):
        wfdb.write_record("memory://write-record/copy.wfdb", source)
    assert not (tmp_path / "copy.hea").exists()


def test_missing_or_mismatched_values(tmp_path):
    """A header-only record or a mismatched request has no values to write."""
    source = read_mutable_record(
        "sample-data/100", layout="uniform", stop=10, kind="digital"
    )
    with pytest.raises(ValueError, match="No loaded signal values"):
        wfdb.write_record(tmp_path / "copy", source, kind="physical")
    source.d_signal = None
    with pytest.raises(ValueError, match="No loaded signal values"):
        wfdb.write_record(tmp_path / "copy", source)


@pytest.mark.parametrize(
    ("kind", "layout", "field"),
    [
        ("physical", "uniform", "p_signal"),
        ("digital", "uniform", "d_signal"),
        ("physical", "expanded", "e_p_signal"),
        ("digital", "expanded", "e_d_signal"),
    ],
)
def test_write_rejects_stated_count_that_disagrees_with_values(
    tmp_path, kind, layout, field
):
    """A stated n_sig cannot be silently replaced by the signal array count."""
    source = read_mutable_record("sample-data/100", stop=4, kind=kind, layout=layout)
    source.n_sig = 5
    path = tmp_path / "copy"

    with pytest.raises(ValueError, match=f"{field} channel count 2.*n_sig=5"):
        wfdb.write_record(path, source)

    assert source.n_sig == 5
    assert not path.with_suffix(".hea").exists()


def test_record_write_reports_sliced_signal_width(tmp_path):
    """An edited array gets a clear count error before conversion or files."""
    source = read_mutable_record("sample-data/100", layout="uniform", stop=4)
    source.p_signal = source.p_signal[:, :1]
    path = tmp_path / "copy"

    with pytest.raises(ValueError, match="p_signal channel count 1.*n_sig=2"):
        source.write(path)

    assert source.n_sig == 2
    assert not path.with_suffix(".hea").exists()


@pytest.mark.parametrize("field", ["signal_names", "fmt", "file_name"])
def test_write_rejects_per_channel_field_length(tmp_path, field):
    """Header fields must align with the selected signal array."""
    source = read_mutable_record("sample-data/100", layout="uniform", stop=4)
    setattr(source, field, getattr(source, field)[:1])
    path = tmp_path / "copy"
    header_field = "sig_name" if field == "signal_names" else field

    with pytest.raises(ValueError, match=f"{header_field} length 1"):
        wfdb.write_record(path, source)

    assert not path.with_suffix(".hea").exists()


def test_write_lists_all_retained_field_mismatches(tmp_path):
    """A subset edit names every field that still needs a matching channel."""
    source = read_mutable_record("sample-data/100", layout="uniform", stop=4)
    source.p_signal = source.p_signal[:, :1]
    source.n_sig = 1
    for field in ("sig_name", "units", "fmt", "adc_gain", "baseline", "file_name"):
        setattr(source, field, getattr(source, field)[:1])
    path = tmp_path / "copy"

    with pytest.raises(ValueError) as error:
        source.write(path)

    message = str(error.value)
    for field in ("samps_per_frame", "skew", "adc_res", "adc_zero", "block_size"):
        assert f"{field} length 2" in message
    for field in ("byte_offset", "init_value", "checksum"):
        assert field not in message
    assert "read_record(..., channels=[...])" in message
    assert not path.with_suffix(".hea").exists()


def test_write_ignores_fields_it_replaces(tmp_path):
    """Stale generated values do not block writing a valid selected view."""
    source = read_mutable_record(
        "sample-data/100", layout="uniform", stop=4, kind="digital"
    )
    source.byte_offset = [0]
    source.init_value = [0]
    source.checksum = [0]
    path = tmp_path / "copy"

    source.write(path)

    header = wfdb.read_header(path)
    assert len(header.signals) == 2
    assert [signal.byte_offset for signal in header.signals] == [None, None]
    assert [signal.init_value for signal in header.signals] == list(source.d_signal[0])
    assert [signal.checksum for signal in header.signals] == source.calc_checksum()
    assert source.byte_offset == source.init_value == source.checksum == [0]


def test_write_ignores_skew_already_applied_on_read(tmp_path):
    """Aligned values do not need a source skew list in the output header."""
    source = read_mutable_record("sample-data/100skew", layout="uniform", stop=4)
    assert source.skew == source._applied_skew == [None, 3]
    source.p_signal = source.p_signal[:, :1]
    source.n_sig = 1
    for field in (
        "file_name",
        "fmt",
        "samps_per_frame",
        "adc_gain",
        "baseline",
        "units",
        "adc_res",
        "adc_zero",
        "block_size",
        "sig_name",
    ):
        setattr(source, field, getattr(source, field)[:1])
    path = tmp_path / "copy"

    source.write(path, signal_alignment="aligned")

    header = wfdb.read_header(path)
    assert header.n_signals == 1
    assert header.signals[0].skew is None


def test_write_rejects_new_skew_on_aligned_values(tmp_path):
    """A changed skew must fail before producing an unreadable output."""
    source = read_mutable_record(
        "sample-data/100skew", layout="uniform", stop=12, kind="digital"
    )
    source.skew[0] = 1
    path = tmp_path / "copy"

    with pytest.raises(ValueError, match="new skew for already aligned channel"):
        source.write(path, signal_alignment="aligned")

    assert not path.with_suffix(".hea").exists()
    assert not path.with_suffix(".dat").exists()
    assert source.skew == [1, 3]


def test_write_clears_retained_source_skew_on_aligned_values(tmp_path):
    """Clearing one channel's skew keeps the other channel aligned."""
    source = read_mutable_record(
        "sample-data/100skew", layout="uniform", stop=12, kind="digital"
    )
    expected = source.d_signal.copy()
    source.skew[0] = 0
    path = tmp_path / "copy"

    source.write(path, signal_alignment="aligned")

    assert [channel.skew for channel in wfdb.read_header(path).signals] == [
        None,
        None,
    ]
    np.testing.assert_array_equal(
        read_mutable_record(path, layout="uniform", kind="digital").d_signal, expected
    )
    assert source.skew == [0, 3]


def _keep_one_channel_in_place(record, index):
    """Leave provenance untouched while editing the loaded channel fields."""
    record.d_signal = record.d_signal[:, index : index + 1]
    record.n_sig = 1
    for field in _header.SIGNAL_SPECS.index:
        values = getattr(record, field)
        if values is not None:
            setattr(record, field, values[index : index + 1])


def test_write_accepts_manual_channel_removal_without_remaining_skew(tmp_path):
    """A cleared-skew subset can be written despite old provenance length."""
    source = read_mutable_record(
        "sample-data/100skew", layout="uniform", stop=12, kind="digital"
    )
    expected = source.d_signal[:, :1].copy()
    _keep_one_channel_in_place(source, 0)
    assert source.skew == [None]
    assert source._applied_skew == [None, 3]
    path = tmp_path / "copy"

    source.write(path)

    assert wfdb.read_header(path).signals[0].skew is None
    np.testing.assert_array_equal(
        read_mutable_record(path, layout="uniform", kind="digital").d_signal, expected
    )


def test_write_rejects_unmapped_skew_after_manual_channel_removal(tmp_path):
    """A nonzero skew needs a known mapping to the applied source channels."""
    source = read_mutable_record(
        "sample-data/100skew", layout="uniform", stop=12, kind="digital"
    )
    _keep_one_channel_in_place(source, 1)
    assert source.skew == [3]
    path = tmp_path / "copy"

    with pytest.raises(ValueError, match="select channels with read_record"):
        source.write(path, signal_alignment="aligned")

    assert not path.with_suffix(".hea").exists()


@pytest.mark.parametrize("writer", ["write", "wrsamp"])
def test_ignored_skew_accepts_manual_channel_subset(tmp_path, writer):
    """A retained source skew follows a manually selected raw channel."""
    source = read_mutable_record(
        "sample-data/100skew", layout="uniform", kind="digital", signal_alignment="raw"
    )
    _keep_one_channel_in_place(source, 1)
    source.record_name = "copy"
    source.file_name = ["copy.dat"]

    if writer == "write":
        source.write(tmp_path / "copy", signal_alignment="raw")
    else:
        source.wrsamp(write_dir=str(tmp_path))

    assert wfdb.read_header(tmp_path / "copy").signals[0].skew == 3
    assert read_mutable_record(
        tmp_path / "copy", layout="uniform", kind="digital"
    ).d_signal.shape == (
        source.sig_len,
        1,
    )


@pytest.mark.parametrize("writer", ["write", "wrsamp"])
def test_ignored_skew_rejects_unmapped_channel_subset(tmp_path, writer):
    """An unmatched skew after channel removal gets selection guidance."""
    source = read_mutable_record(
        "sample-data/100skew",
        layout="uniform",
        stop=200,
        kind="digital",
        signal_alignment="raw",
    )
    _keep_one_channel_in_place(source, 1)
    source.skew = [4]
    source.record_name = "copy"
    source.file_name = ["copy.dat"]

    with pytest.raises(ValueError, match="select channels with read_record"):
        if writer == "write":
            source.write(tmp_path / "copy", signal_alignment="raw")
        else:
            source.wrsamp(write_dir=str(tmp_path))
    assert not (tmp_path / "copy.hea").exists()


def test_write_rejects_non_integer_signal_count(tmp_path):
    """A count with the wrong type raises TypeError before writing."""
    source = read_mutable_record("sample-data/100", layout="uniform", stop=4)
    source.n_sig = "2"
    path = tmp_path / "copy"
    with pytest.raises(TypeError, match="n_sig must be an integer"):
        source.write(path)
    assert not path.with_suffix(".hea").exists()


def test_write_validates_only_selected_signal_form(tmp_path):
    """Other loaded forms need not have the selected form's channel count."""
    source = read_mutable_record(
        "sample-data/100", layout="uniform", stop=4, kind="digital"
    )
    source.p_signal = source.dac()[:, :1]

    with pytest.raises(ValueError, match="p_signal channel count 1"):
        source.write(tmp_path / "physical", kind="physical")

    source.write(tmp_path / "digital", kind="digital")
    written = read_mutable_record(
        tmp_path / "digital", layout="uniform", kind="digital"
    )
    np.testing.assert_array_equal(written.d_signal, source.d_signal)


def test_write_can_infer_an_unset_signal_count(tmp_path):
    """An absent n_sig can still be filled from the selected values."""
    source = read_mutable_record(
        "sample-data/100", layout="uniform", stop=4, kind="digital"
    )
    source.n_sig = None
    source.file_name = None
    path = tmp_path / "copy"
    source.write(path)
    assert wfdb.read_header(path).n_signals == 2
    assert source.n_sig is None


def test_digital_values_require_calibration(tmp_path):
    """Digital samples need a format, gain, and baseline for a valid header."""
    source = wfdb.Record(
        fs=100,
        n_sig=1,
        sig_len=3,
        sig_name=["I"],
        units=["mV"],
        d_signal=np.array([[0], [1], [2]], dtype=np.int16),
    )
    with pytest.raises(
        ValueError, match="Digital values require fmt, adc_gain, baseline"
    ):
        wfdb.write_record(tmp_path / "x", source)


@pytest.mark.parametrize("writer", ["function", "method"])
@pytest.mark.parametrize("expanded", [False, True])
@pytest.mark.parametrize(
    ("fmt", "pattern"),
    [
        (["16", None], r"digital channel 1 needs a writable format"),
        ([None, None], r"digital channel 0 needs a writable format"),
        (["16", "999"], r"only supports writing.*\(unsupported: 999\)"),
        (["16", "8"], r"only supports writing.*\(unsupported: 8\)"),
        (["16", 16], r"only supports writing.*\(unsupported: 16\)"),
    ],
)
def test_digital_non_flattened_invalid_format_raises_value_error(
    tmp_path, writer, expanded, fmt, pattern
):
    """Non-flattened digital records reject bad formats before writing files."""
    signals = (
        {
            "e_d_signal": [
                np.array([1, 3], dtype=np.int16),
                np.array([2, 4], dtype=np.int16),
            ],
            "samps_per_frame": [1, 1],
        }
        if expanded
        else {"d_signal": np.array([[1, 2], [3, 4]], dtype=np.int16)}
    )
    record = wfdb.Record(
        fs=100,
        n_sig=2,
        sig_len=2,
        sig_name=["I", "II"],
        units=["mV", "mV"],
        fmt=fmt,
        adc_gain=[200.0, 200.0],
        baseline=[0, 0],
        adc_res=None,
        **signals,
    )
    destination = tmp_path / "out"

    with pytest.raises(ValueError, match=pattern):
        if writer == "function":
            wfdb.write_record(destination, record)
        else:
            record.write(destination)

    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("writer", ["function", "method"])
@pytest.mark.parametrize("expanded", [False, True])
@pytest.mark.parametrize(
    ("fmt", "expected_error", "pattern"),
    [
        (
            ["16", None],
            TypeError,
            r"Channel 1 of field `fmt` must be one of the following types",
        ),
        (
            [None, None],
            TypeError,
            r"Channel 0 of field `fmt` must be one of the following types",
        ),
        (
            ["16", 16],
            TypeError,
            r"Channel 1 of field `fmt` must be one of the following types",
        ),
        (["16", "999"], ValueError, r"File formats must be valid WFDB dat formats"),
        (["16", "8"], ValueError, r"only supports writing.*\(unsupported: 8\)"),
    ],
)
def test_physical_non_flattened_invalid_format_fails_without_files(
    tmp_path, writer, expanded, fmt, expected_error, pattern
):
    """Non-flattened physical records reject bad formats before writing files."""
    signals = (
        {
            "e_p_signal": [
                np.array([0.1, 0.3], dtype=np.float64),
                np.array([0.2, 0.4], dtype=np.float64),
            ],
            "samps_per_frame": [1, 1],
        }
        if expanded
        else {"p_signal": np.array([[0.1, 0.2], [0.3, 0.4]], dtype=np.float64)}
    )
    record = wfdb.Record(
        fs=100,
        n_sig=2,
        sig_len=2,
        sig_name=["I", "II"],
        units=["mV", "mV"],
        fmt=fmt,
        adc_gain=[200.0, 200.0],
        baseline=[0, 0],
        adc_res=None,
        **signals,
    )
    destination = tmp_path / "out"

    with pytest.raises(expected_error, match=pattern):
        if writer == "function":
            wfdb.write_record(destination, record)
        else:
            record.write(destination)

    assert list(tmp_path.iterdir()) == []
