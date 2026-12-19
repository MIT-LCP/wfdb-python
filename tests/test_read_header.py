"""Typed source-header reads alongside the legacy rdheader API."""

import datetime
import pickle
import zipfile
from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

import wfdb


def test_single_segment_header_is_structured_and_immutable():
    """A signal header groups calibration and storage fields per channel."""
    header = wfdb.read_header("sample-data/100")

    assert isinstance(header, wfdb.SingleSegmentHeader)
    assert isinstance(header, wfdb.io.SingleSegmentHeader)
    assert (header.record_name, header.n_signals, header.fs, header.n_frames) == (
        "100",
        2,
        360,
        650000,
    )
    assert isinstance(header.signals, tuple)
    assert not hasattr(header, "p_signal")
    first = header.signals[0]
    assert isinstance(first, wfdb.SignalHeader)
    assert (first.name, first.file_name, first.format) == (
        "MLII",
        "100.dat",
        "212",
    )
    assert (first.samples_per_frame, first.adc_gain, first.baseline) == (
        1,
        200.0,
        1024,
    )
    with pytest.raises(FrozenInstanceError):
        header.n_frames = 5
    with pytest.raises(FrozenInstanceError):
        first.name = "changed"
    assert pickle.loads(pickle.dumps(header)) == header


def test_signal_header_keeps_source_skew():
    """The structured header describes skew even when a read aligns values."""
    header = wfdb.read_header("sample-data/100skew")

    assert [signal.skew for signal in header.signals] == [None, 3]


def test_header_filename_is_accepted():
    """Header readers accept complete filenames without loading data files."""
    assert wfdb.read_header("sample-data/100.hea") == wfdb.read_header(
        "sample-data/100"
    )
    path = "sample-data/multi-segment/041s/041s"
    assert wfdb.read_multi_segment_headers(path + ".hea") == (
        wfdb.read_multi_segment_headers(path)
    )


def test_read_header_needs_no_signal_file(tmp_path):
    """Reading metadata does not open the data file named in the header."""
    path = Path(tmp_path) / "100"
    path.with_suffix(".hea").write_bytes(Path("sample-data/100.hea").read_bytes())

    header = wfdb.read_header(path)

    assert header.n_frames == 650000
    assert header.signals[0].file_name == "100.dat"
    assert not path.with_suffix(".dat").exists()


@pytest.mark.parametrize("exponent", ["e", "E"])
def test_header_numbers_with_exponents(tmp_path, exponent):
    """Exponents are valid in frequencies, the base counter and the ADC gain."""
    path = tmp_path / "t.hea"
    path.write_text(
        f"t 1 3.6{exponent}2/1{exponent}+1(-2.5{exponent}-1) 10\n"
        f"~ 0 2{exponent}2(3)/mV 12 0 0 0 0 x\n"
    )

    header = wfdb.read_header(path)

    assert header.fs == 360
    assert header.counter_frequency == 10
    assert header.base_counter == -0.25
    assert header.n_frames == 10
    assert header.signals[0].adc_gain == 200
    assert header.signals[0].baseline == 3


@pytest.mark.parametrize("fs", ["0", "-360", "-3.6e2", "1e999"])
def test_sampling_frequency_must_be_positive(tmp_path, fs):
    """A sampling frequency that is not greater than zero is an error."""
    path = tmp_path / "t.hea"
    path.write_text(f"t 1 {fs} 10\n~ 0 200 12 0 0 0 0 x\n")
    with pytest.raises(ValueError, match="sampling frequency"):
        wfdb.read_header(path)
    with pytest.raises(ValueError, match="sampling frequency"):
        wfdb.rdheader(str(tmp_path / "t"))


@pytest.mark.parametrize("counter_freq", ["0", "-1000", "-1e3"])
def test_counter_frequency_not_positive_is_not_given(tmp_path, counter_freq):
    """A counter frequency that is not greater than zero is not given."""
    path = tmp_path / "t.hea"
    path.write_text(f"t 1 360/{counter_freq}(5) 10\n~ 0 200 12 0 0 0 0 x\n")
    header = wfdb.read_header(path)
    assert header.fs == 360
    assert header.counter_frequency is None
    assert wfdb.rdheader(str(tmp_path / "t")).counter_freq is None


def test_omitted_optional_signal_fields_remain_none(tmp_path):
    """Omitted signal fields other than the baseline remain None."""
    path = Path(tmp_path) / "t.hea"
    path.write_text("t 1 100 1\nt.dat 16\n")

    signal = wfdb.read_header(path.with_suffix("")).signals[0]

    assert signal.baseline == 0
    assert signal.adc_zero is None
    assert signal.adc_res is None
    assert signal.init_value is None


def test_multisegment_headers_expose_segment_lines_only(tmp_path):
    """A multi-segment header does not require its segment header files."""
    fixed = wfdb.read_header("sample-data/multi-segment/041s/041s")
    assert isinstance(fixed, wfdb.MultiSegmentHeader)
    assert fixed.layout == "fixed"
    assert fixed.n_segments == 2
    assert isinstance(fixed.segments[0], wfdb.SegmentReference)
    assert isinstance(fixed.segments[0], wfdb.io.SegmentReference)
    assert [(segment.name, segment.n_frames) for segment in fixed.segments] == [
        ("041s01", 1000),
        ("041s02", 1000),
    ]
    first_segment = wfdb.read_header(
        Path("sample-data/multi-segment/041s") / fixed.segments[0].name
    )
    assert isinstance(first_segment, wfdb.SingleSegmentHeader)
    assert first_segment.signals[0].name == "III"
    assert fixed.base_datetime == datetime.datetime(1994, 10, 26, 8, 26, 4)

    source = Path("sample-data/multi-segment/p000878/p000878-2137-10-26-16-57.hea")
    target = Path(tmp_path) / source.name
    target.write_bytes(source.read_bytes())
    variable = wfdb.read_header(target.with_suffix(""))
    assert isinstance(variable, wfdb.MultiSegmentHeader)
    assert variable.layout == "variable"
    assert [(segment.name, segment.n_frames) for segment in variable.segments[:2]] == [
        ("3269321_layout", 0),
        ("~", 3750),
    ]


def test_omitted_length_remains_unknown_in_source_header():
    """A header read does not infer missing length from the signal file."""
    header = wfdb.read_header("sample-data/100-no-len")
    selected = wfdb.rdrecord("sample-data/100-no-len", sampfrom=2, sampto=6)

    assert header.n_frames is None
    assert selected.sig_len == 4


def test_read_header_from_archive(tmp_path):
    """The new reader accepts the same local archive form as rdheader."""
    path = Path(tmp_path) / "100.wfdb"
    with zipfile.ZipFile(path, "w") as archive:
        archive.write("sample-data/100.hea", "100.hea")

    header = wfdb.read_header(path)

    assert isinstance(header, wfdb.SingleSegmentHeader)
    assert header.signals[0].name == "MLII"


def test_read_header_from_multisegment_archive(tmp_path):
    """Select a referenced segment header from the same archive."""
    source = Path("sample-data/multi-segment/041s")
    path = Path(tmp_path) / "041s.wfdb"
    with zipfile.ZipFile(path, "w") as archive:
        for name in ("041s", "041s01", "041s02"):
            archive.write(source / f"{name}.hea", f"{name}.hea")

    main = wfdb.read_header(path)
    assert isinstance(main, wfdb.MultiSegmentHeader)
    first = wfdb.read_header(path, segment=main.segments[0].name)
    assert isinstance(first, wfdb.SingleSegmentHeader)
    assert first.record_name == "041s01"
    assert first.signals[0].name == "III"

    with pytest.raises(FileNotFoundError, match="missing.hea"):
        wfdb.read_header(path, segment="missing")
    with pytest.raises(TypeError, match="unexpected keyword argument 'pn_dir'"):
        wfdb.read_header(path, pn_dir="mitdb", segment="041s01")
    with pytest.raises(ValueError, match="requires a .wfdb archive"):
        wfdb.read_header(source / "041s", segment="041s01")


def test_read_layout_header_from_archive(tmp_path):
    """A variable-layout segment can be read without signal files."""
    source = Path("sample-data/multi-segment/p000878")
    name = "p000878-2137-10-26-16-57"
    path = Path(tmp_path) / f"{name}.wfdb"
    with zipfile.ZipFile(path, "w") as archive:
        for header in (name, "3269321_layout"):
            archive.write(source / f"{header}.hea", f"{header}.hea")

    main = wfdb.read_header(path)
    assert isinstance(main, wfdb.MultiSegmentHeader)
    assert main.layout == "variable"
    layout = wfdb.read_header(path, segment=main.segments[0].name)
    assert isinstance(layout, wfdb.SingleSegmentHeader)
    assert layout.n_frames == 0
    assert len(layout.signals) == main.n_signals


def test_read_multi_segment_headers_needs_only_two_headers(tmp_path):
    """Variable layout metadata is available without samples or data headers."""
    source = Path("sample-data/multi-segment/s25047")
    name = "s25047-2704-05-04-10-44"
    for header in (name, "3234460_layout"):
        (tmp_path / f"{header}.hea").write_bytes(
            (source / f"{header}.hea").read_bytes()
        )

    headers = wfdb.read_multi_segment_headers(tmp_path / name)

    assert isinstance(headers, wfdb.MultiSegmentHeaderBundle)
    assert isinstance(headers.main_header, wfdb.MultiSegmentHeader)
    assert headers.main_header.layout == "variable"
    assert headers.signal_reference == headers.main_header.segments[0]
    assert headers.signal_header.record_name == "3234460_layout"
    assert headers.signal_header.n_frames == 0
    assert [signal.name for signal in headers.signal_header.signals] == [
        "II",
        "V",
        "ABP",
    ]
    assert sorted(path.name for path in tmp_path.iterdir()) == [
        "3234460_layout.hea",
        f"{name}.hea",
    ]
    assert pickle.loads(pickle.dumps(headers)) == headers


def test_read_channel_header_has_one_type_for_single_and_variable_layout(tmp_path):
    """Header-only callers get channel details without opening signal files."""
    single = wfdb.read_channel_header("sample-data/100")
    assert isinstance(single, wfdb.SingleSegmentHeader)
    assert single == wfdb.read_header("sample-data/100")
    assert single.signals[0].units == "mV"
    assert single.signals[0].samples_per_frame == 1

    source = Path("sample-data/multi-segment/s25047")
    name = "s25047-2704-05-04-10-44"
    for header in (name, "3234460_layout"):
        (tmp_path / f"{header}.hea").write_bytes(
            (source / f"{header}.hea").read_bytes()
        )
    variable = wfdb.read_channel_header(tmp_path / name)
    assert isinstance(variable, wfdb.SingleSegmentHeader)
    assert variable.record_name == "3234460_layout"
    assert [signal.name for signal in variable.signals] == ["II", "V", "ABP"]
    assert sorted(path.suffix for path in tmp_path.iterdir()) == [".hea", ".hea"]


def test_read_channel_header_requires_one_explicit_path():
    """The new reader does not accept the deprecated remote-location argument."""
    with pytest.raises(TypeError, match="pn_dir"):
        wfdb.read_channel_header("100", pn_dir="mitdb/1.0.0")


def test_read_multi_segment_headers_skips_fixed_layout_gap(tmp_path):
    """The first real data segment defines fixed-layout signal metadata."""
    (tmp_path / "m.hea").write_text("m/2 1 100 4\n~ 2\ns 2\n")
    (tmp_path / "s.hea").write_text("s 1 100 2\ns.dat 16 200/mV 16 0 0 0 0 I\n")

    headers = wfdb.read_multi_segment_headers(tmp_path / "m")

    assert headers.main_header.layout == "fixed"
    assert headers.signal_reference == wfdb.SegmentReference("s", 2)
    assert headers.signal_header.record_name == "s"
    assert headers.signal_header.signals[0].name == "I"

    signal_header = wfdb.read_channel_header(tmp_path / "m")
    assert signal_header == headers.signal_header
    assert signal_header.signals[0].units == "mV"
    assert signal_header.signals[0].samples_per_frame == 1


def test_read_multi_segment_headers_with_only_gaps(tmp_path):
    """No channel-defining header is invented when all segments are gaps."""
    (tmp_path / "m.hea").write_text("m/1 1 100 2\n~ 2\n")

    headers = wfdb.read_multi_segment_headers(tmp_path / "m")

    assert headers.main_header.segments == (wfdb.SegmentReference("~", 2),)
    assert headers.signal_reference is None
    assert headers.signal_header is None
    assert wfdb.read_channel_header(tmp_path / "m") is None


def test_read_multi_segment_headers_rejects_missing_layout(tmp_path):
    """A zero-length gap cannot serve as a variable-layout specification."""
    (tmp_path / "m.hea").write_text("m/2 1 100 2\n~ 0\ns 2\n")

    with pytest.raises(ValueError, match="has no layout header"):
        wfdb.read_multi_segment_headers(tmp_path / "m")


def test_read_multi_segment_headers_rejects_nested_segment(tmp_path):
    """A referenced segment cannot itself have a segment list."""
    (tmp_path / "m.hea").write_text("m/1 1 100 2\ns 2\n")
    (tmp_path / "s.hea").write_text("s/1 1 100 2\nt 2\n")

    with pytest.raises(ValueError, match="s is not a single-segment header"):
        wfdb.read_multi_segment_headers(tmp_path / "m")


def test_read_multi_segment_headers_from_archive(tmp_path):
    """The archive form reads its main and layout headers only."""
    source = Path("sample-data/multi-segment/p000878")
    name = "p000878-2137-10-26-16-57"
    path = tmp_path / f"{name}.wfdb"
    with zipfile.ZipFile(path, "w") as archive:
        for header in (name, "3269321_layout"):
            archive.write(source / f"{header}.hea", f"{header}.hea")

    headers = wfdb.read_multi_segment_headers(path)

    assert headers.main_header.layout == "variable"
    assert headers.signal_reference.name == "3269321_layout"
    assert headers.signal_header.n_frames == 0
    assert len(headers.signal_header.signals) == headers.main_header.n_signals
    assert wfdb.read_channel_header(path) == headers.signal_header


def test_read_multi_segment_headers_requires_multi_segment_record(tmp_path):
    """A single-segment record does not have a separate channel source."""
    with pytest.raises(ValueError, match="not a multi-segment record"):
        wfdb.read_multi_segment_headers("sample-data/100")

    source = Path("sample-data/multi-segment/s25047")
    name = "s25047-2704-05-04-10-44"
    (tmp_path / f"{name}.hea").write_bytes((source / f"{name}.hea").read_bytes())
    with pytest.raises(FileNotFoundError, match="3234460_layout.hea"):
        wfdb.read_multi_segment_headers(tmp_path / name)


@pytest.mark.network
def test_read_multi_segment_headers_from_physionet():
    """The metadata-only read resolves both headers at a PhysioNet URI."""
    headers = wfdb.read_multi_segment_headers(
        "physionet://mimic3wdb/1.0/30/3000003/3000003"
    )

    assert headers.main_header.layout == "variable"
    assert headers.signal_reference.name == "3000003_layout"
    assert [signal.name for signal in headers.signal_header.signals] == [
        "I",
        "II",
        "V",
        "ABP",
        "V+",
    ]


def test_rdheader_keeps_legacy_return_type():
    """Existing callers still receive a mutable Record or MultiRecord."""
    single = wfdb.rdheader("sample-data/100")
    multi = wfdb.rdheader("sample-data/multi-segment/041s/041s")

    assert isinstance(single, wfdb.Record)
    assert isinstance(multi, wfdb.MultiRecord)
    single.sig_name[0] = "changed"
    assert single.sig_name[0] == "changed"
