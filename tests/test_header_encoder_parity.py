"""Temporary byte comparisons while both writer paths exist."""

import copy
from datetime import date, time
from pathlib import Path

import numpy as np
import pytest

import wfdb
from wfdb.io import _header, _signal
from wfdb.io import record as record_module
from wfdb.io import signal_write as signal_write_module
from wfdb.io.signal_values import SignalRead

HEADERS = tuple(sorted(Path("sample-data").rglob("*.hea")))
EXPECTED_UNREADABLE = {
    Path("sample-data/1003.hea"): FileNotFoundError,
    Path("sample-data/multi-segment/p000878/3269321_layout.hea"): ValueError,
    Path("sample-data/multi-segment/s00001/3248903_layout.hea"): ValueError,
    Path("sample-data/multi-segment/s00001/3975656_layout.hea"): ValueError,
    Path("sample-data/multi-segment/s00001/s00001-2896-10-09-01-56n.hea"): ValueError,
    Path("sample-data/multi-segment/s25047/3234460_0002.hea"): ValueError,
    Path("sample-data/multi-segment/s25047/3234460_0005.hea"): ValueError,
    Path("sample-data/multi-segment/s25047/3234460_0007.hea"): ValueError,
    Path("sample-data/multi-segment/s25047/3234460_0009.hea"): ValueError,
    Path("sample-data/multi-segment/s25047/3234460_0011.hea"): ValueError,
    Path("sample-data/multi-segment/s25047/3234460_layout.hea"): ValueError,
}
LEGACY_WRITE_PATCHES = (
    (wfdb, "write_signals", signal_write_module._legacy_write_signals),
    (
        signal_write_module,
        "write_signals",
        signal_write_module._legacy_write_signals,
    ),
    (SignalRead, "write", SignalRead._legacy_write),
    (wfdb, "write_record", record_module._legacy_write_record),
    (record_module, "write_record", record_module._legacy_write_record),
    (
        _signal.SignalMixin,
        "wr_dat_files",
        _signal.SignalMixin._legacy_wr_dat_files,
    ),
    (
        record_module,
        "_write_prepared_files",
        record_module._legacy_write_prepared_files,
    ),
    (
        _header.HeaderMixin,
        "_write_checked_header",
        _header.HeaderMixin._legacy_write_checked_header,
    ),
    (
        _header.HeaderMixin,
        "wr_header_file",
        _header.HeaderMixin._legacy_wr_header_file,
    ),
    (
        _header.MultiHeaderMixin,
        "wrheader",
        _header.MultiHeaderMixin._legacy_wrheader,
    ),
    (
        _header.MultiHeaderMixin,
        "wr_header_file",
        _header.MultiHeaderMixin._legacy_wr_header_file,
    ),
)
READABLE_MASTER_HEADERS = (
    "sample-data/multi-segment/041s/041s",
    "sample-data/multi-segment/fixed1/v102s",
    "sample-data/multi-segment/s00001/s00001-2896-10-09-01-56",
    "sample-data/multi-segment/s00001/s00001-2896-10-10-00-31",
    "sample-data/multi-segment/s25047/s25047-2704-05-04-10-44",
)


def _files(root):
    """Capture every file a write produced, including a partial write."""
    return {
        path.relative_to(root).as_posix(): path.read_bytes()
        for path in root.rglob("*")
        if path.is_file()
    }


def _compare_writes(tmp_path, monkeypatch, write, legacy_patches=LEGACY_WRITE_PATCHES):
    """Write through each serializer and compare outcomes and all file bytes."""
    outcomes = []
    for legacy in (True, False):
        root = tmp_path / ("legacy" if legacy else "explicit")
        root.mkdir()
        with monkeypatch.context() as patch:
            if legacy:
                for owner, name, implementation in legacy_patches:
                    patch.setattr(owner, name, implementation)
            try:
                write(root / "copy")
            except Exception as error:
                outcome = (type(error), str(error).replace(str(root), "<root>"))
            else:
                outcome = None
        outcomes.append((outcome, _files(root)))
    assert outcomes[0] == outcomes[1]
    return outcomes[0]


@pytest.mark.parametrize("header", HEADERS, ids=lambda path: str(path))
@pytest.mark.parametrize("kind", ["physical", "digital"])
@pytest.mark.parametrize("layout", ["uniform", "expanded"])
def test_sample_record_bytes_match_legacy_header_serializer(
    tmp_path, monkeypatch, header, kind, layout
):
    """Every readable sample header writes identical files in both paths."""
    try:
        source = wfdb.read_record(
            header.with_suffix(""),
            stop=8,
            kind=kind,
            layout=layout,
            combine_segments=True,
        )
    except (FileNotFoundError, ValueError) as error:
        expected = EXPECTED_UNREADABLE.get(header)
        if expected is None or not isinstance(error, expected):
            raise
        pytest.skip(f"known unreadable sample: {type(error).__name__}")
    assert header not in EXPECTED_UNREADABLE, "update the expected unreadable list"
    if not isinstance(source, wfdb.Record) or source.n_sig == 0:
        pytest.skip("sample has no loaded signal values")

    def write(path):
        wfdb.write_record(path, source, signal_alignment="aligned")

    _compare_writes(tmp_path, monkeypatch, write)


def test_record_line_details_match_legacy_header_serializer(tmp_path, monkeypatch):
    """Counter, fractional frequency, date, time, and comments keep their bytes."""
    record = wfdb.Record(
        record_name="source",
        n_sig=1,
        fs=128.0,
        counter_freq=250.25,
        base_counter=12,
        sig_len=3,
        base_time=time(8, 26, 4, 120000),
        base_date=date(2020, 2, 3),
        comments=["record comment"],
        sig_name=["I"],
        units=["mV"],
        fmt=["16"],
        adc_gain=[200.0],
        baseline=[0],
        d_signal=np.array([[1], [2], [3]], dtype="int16"),
    )

    def write(path):
        wfdb.write_record(path, record)

    outcome, files = _compare_writes(tmp_path, monkeypatch, write)
    assert outcome is None
    assert "copy.hea" in files


def test_masked_mixed_formats_match_legacy_header_serializer(tmp_path, monkeypatch):
    """The array writer preserves both format-specific missing markers."""
    values = np.ma.array(
        [[1, 2], [0, 0], [3, 4]],
        mask=[[False, False], [True, True], [False, False]],
        dtype="int16",
    )

    def write(path):
        wfdb.write_signals(
            path,
            values,
            fs=125,
            kind="digital",
            formats=["16", "212"],
            channel_names=["I", "II"],
            units=["mV", "mV"],
            adc_gain=[200.0, 200.0],
            baseline=[0, 0],
        )

    outcome, files = _compare_writes(tmp_path, monkeypatch, write)
    assert outcome is None
    assert "copy.hea" in files


@pytest.mark.parametrize("calibration", ["explicit", "inferred"])
def test_physical_array_writer_matches_legacy(tmp_path, monkeypatch, calibration):
    """Physical conversion and missing values keep their output bytes."""
    values = np.array([[0.1, 0.2], [np.nan, -0.3], [0.4, 0.5]])

    def write(path):
        kwargs = (
            {"adc_gain": [200.0, 100.0], "baseline": [0, 0]}
            if calibration == "explicit"
            else {}
        )
        wfdb.write_signals(
            path,
            values,
            fs=125,
            kind="physical",
            formats=["16", "24"],
            channel_names=["I", "II"],
            units=["mV", "mV"],
            **kwargs,
        )

    outcome, files = _compare_writes(tmp_path, monkeypatch, write)
    assert outcome is None
    assert len([name for name in files if name.endswith(".dat")]) == 2


@pytest.mark.parametrize("fmt", _signal.WRITABLE_FMTS)
@pytest.mark.parametrize("expanded", [False, True])
def test_all_dat_formats_match_legacy_write(tmp_path, monkeypatch, fmt, expanded):
    """Both array layouts produce identical bytes for every writable format."""
    uniform = np.array([[1, -2], [3, 4], [-5, 6], [7, -8]], dtype=np.int16)
    values = [uniform[:, 0].repeat(2), uniform[:, 1].repeat(2)] if expanded else uniform

    def write(path):
        wfdb.write_signals(
            path,
            values,
            fs=125,
            kind="digital",
            formats=fmt,
            channel_names=["I", "II"],
            units=["mV", "mV"],
            samples_per_frame=[2, 2] if expanded else None,
            adc_gain=[200.0, 200.0],
            baseline=[0, 0],
            missing="none",
        )

    outcome, files = _compare_writes(tmp_path, monkeypatch, write)
    assert outcome is None
    assert "copy.dat" in files


def test_expanded_mixed_formats_and_masks_match_legacy_write(tmp_path, monkeypatch):
    """Different sample rates and missing markers retain per-file bytes."""
    values = [
        np.ma.array([1, 2, 3, 4], mask=[0, 1, 0, 0], dtype=np.int16),
        np.ma.array([-1, -2], mask=[0, 1], dtype=np.int16),
    ]

    def write(path):
        wfdb.write_signals(
            path,
            values,
            fs=125,
            kind="digital",
            formats=["16", "212"],
            channel_names=["I", "II"],
            units=["mV", "mV"],
            samples_per_frame=[2, 1],
            adc_gain=[200.0, 200.0],
            baseline=[0, 0],
        )

    outcome, files = _compare_writes(tmp_path, monkeypatch, write)
    assert outcome is None
    assert len([name for name in files if name.endswith(".dat")]) == 2


def test_dat_byte_offset_matches_legacy_write(tmp_path, monkeypatch):
    """A direct Record write retains the declared leading bytes."""

    def write(path):
        record = wfdb.Record(
            record_name="copy",
            n_sig=1,
            fs=125,
            sig_len=3,
            sig_name=["I"],
            units=["mV"],
            fmt=["16"],
            adc_gain=[200.0],
            baseline=[0],
            d_signal=np.array([[1], [2], [3]], dtype=np.int16),
        )
        record.set_d_features()
        record.byte_offset = [3]
        record.set_defaults()
        record.wrsamp(write_dir=str(path.parent))

    outcome, files = _compare_writes(tmp_path, monkeypatch, write)
    assert outcome is None
    assert files["copy.dat"].startswith(b"\0\0\0")


@pytest.mark.parametrize("expanded", [False, True])
@pytest.mark.parametrize("declaration", ["omitted", "partial", "equivalent", "stale"])
def test_declared_checksums_match_legacy_write(
    tmp_path, monkeypatch, expanded, declaration
):
    """Checksum declarations keep the legacy output or error."""
    uniform = np.array([[1, -2], [3, 4], [-5, 6]], dtype=np.int16)

    def write(path):
        record = wfdb.Record(
            record_name="copy",
            n_sig=2,
            fs=125,
            sig_len=3,
            sig_name=["I", "II"],
            units=["mV", "mV"],
            fmt=["16", "16"],
            adc_gain=[200.0, 200.0],
            baseline=[0, 0],
            samps_per_frame=[1, 1],
            e_d_signal=[uniform[:, 0].copy(), uniform[:, 1].copy()]
            if expanded
            else None,
            d_signal=None if expanded else uniform.copy(),
        )
        record.set_d_features(expanded=expanded)
        calculated = record.checksum
        record.checksum = {
            "omitted": None,
            "partial": [None, calculated[1]],
            "equivalent": [calculated[0] + 65536, calculated[1] - 65536],
            "stale": [calculated[0] + 1, calculated[1] - 1],
        }[declaration]
        record.set_defaults()
        record.wrsamp(expanded=expanded, write_dir=str(path.parent))

    outcome, files = _compare_writes(tmp_path, monkeypatch, write)
    if declaration in ("omitted", "partial"):
        assert outcome is not None
        assert files == {}
    else:
        assert outcome is None
        assert "copy.hea" in files
        header = wfdb.rdheader(str(tmp_path / "explicit" / "copy"))
        assert header.init_value == [1, -2]
        assert header.checksum == (
            [131071, -65528] if declaration == "equivalent" else [65535, 8]
        )


def test_modern_write_does_not_call_record_checksum_method(tmp_path, monkeypatch):
    """The write path calculates checksums from explicit digital arrays."""
    source = wfdb.read_record(
        "sample-data/100", stop=8, kind="digital", layout="uniform"
    )

    def fail_if_called(*args, **kwargs):
        raise AssertionError("Record.calc_checksum was called")

    monkeypatch.setattr(wfdb.Record, "calc_checksum", fail_if_called)
    wfdb.write_record(tmp_path / "copy", source)
    assert (tmp_path / "copy.hea").exists()


@pytest.mark.parametrize("kind", ["physical", "digital"])
@pytest.mark.parametrize("layout", ["uniform", "expanded"])
def test_full_flattened_multi_segment_bytes_match(tmp_path, monkeypatch, kind, layout):
    """A full-length flattened multi-segment write has identical bytes."""
    source = wfdb.read_record(
        "sample-data/multi-segment/041s/041s", kind=kind, layout=layout
    )

    def write(path):
        wfdb.write_record(path, source, signal_alignment="aligned")

    outcome, files = _compare_writes(tmp_path, monkeypatch, write)
    assert outcome is None
    assert "copy.hea" in files


@pytest.mark.parametrize("kind", ["physical", "digital"])
@pytest.mark.parametrize("layout", ["uniform", "expanded"])
def test_selected_skewed_record_bytes_match_legacy_write(
    tmp_path, monkeypatch, kind, layout
):
    """Selected, aligned skewed values keep their exact written bytes."""
    source = wfdb.read_record(
        "sample-data/100skew",
        stop=20,
        channels=[1, 0],
        kind=kind,
        layout=layout,
    )

    def write(path):
        wfdb.write_record(path, source, signal_alignment="aligned")

    outcome, files = _compare_writes(tmp_path, monkeypatch, write)
    assert outcome is None
    assert "copy.hea" in files


def test_short_raw_skew_write_error_matches_legacy(tmp_path, monkeypatch):
    """An incomplete raw read fails before either path creates a file."""
    source = wfdb.read_record(
        "sample-data/100skew",
        stop=20,
        kind="digital",
        layout="uniform",
        signal_alignment="raw",
    )

    def write(path):
        wfdb.write_record(path, source, signal_alignment="raw")

    outcome, files = _compare_writes(tmp_path, monkeypatch, write)
    assert outcome is not None
    assert files == {}


def test_write_record_does_not_create_a_record_adapter(tmp_path, monkeypatch):
    """The modern writer converts to private model state at the boundary."""
    source = wfdb.read_record(
        "sample-data/100", stop=8, kind="digital", layout="uniform"
    )

    def fail_if_called(*args, **kwargs):
        raise AssertionError("legacy Record write adapter was called")

    monkeypatch.setattr(record_module, "_prepare_record_for_write", fail_if_called)
    monkeypatch.setattr(wfdb.Record, "wrsamp", fail_if_called)
    wfdb.write_record(tmp_path / "copy", source)
    assert (tmp_path / "copy.hea").exists()


def test_signal_read_write_bytes_match_legacy_header_serializer(tmp_path, monkeypatch):
    """SignalRead.write uses the same header bytes through either path."""
    read = wfdb.read_signals(
        "sample-data/100", kind="digital", layout="uniform", stop=32
    )

    def write(path):
        read.write(path)

    outcome, files = _compare_writes(tmp_path, monkeypatch, write)
    assert outcome is None
    assert "copy.hea" in files


@pytest.mark.parametrize("kind", ["physical", "digital"])
@pytest.mark.parametrize("layout", ["uniform", "expanded"])
def test_selected_signal_read_model_bytes_match_legacy(
    tmp_path, monkeypatch, kind, layout
):
    """SignalRead writes selected skewed channels identically."""
    source = wfdb.read_signals(
        "sample-data/100skew",
        stop=20,
        channels=[1, 0],
        kind=kind,
        layout=layout,
    )

    def write(path):
        source.write(path, signal_alignment="aligned")

    outcome, files = _compare_writes(tmp_path, monkeypatch, write)
    assert outcome is None
    assert "copy.hea" in files


def test_signal_read_masked_write_matches_legacy(tmp_path, monkeypatch):
    """A masked digital read retains gaps through both write paths."""
    source_values = np.ma.array(
        [[1, 2], [0, 0], [3, 4]],
        mask=[[False, False], [True, True], [False, False]],
        dtype=np.int16,
    )
    wfdb.write_signals(
        tmp_path / "source",
        source_values,
        fs=125,
        kind="digital",
        formats=["16", "212"],
        channel_names=["I", "II"],
        units=["mV", "mV"],
        adc_gain=[200.0, 200.0],
        baseline=[0, 0],
    )
    source = wfdb.read_signals(tmp_path / "source", kind="digital", layout="uniform")

    def write(path):
        source.write(path)

    outcome, files = _compare_writes(tmp_path, monkeypatch, write)
    assert outcome is None
    assert len([name for name in files if name.endswith(".dat")]) == 2


def test_signal_read_write_does_not_call_record_writer(tmp_path, monkeypatch):
    """SignalRead sends selected values through private write state."""
    source = wfdb.read_signals(
        "sample-data/100", stop=8, kind="digital", layout="uniform"
    )

    def fail_if_called(*args, **kwargs):
        raise AssertionError("Record.wrsamp was called")

    monkeypatch.setattr(wfdb.Record, "wrsamp", fail_if_called)
    source.write(tmp_path / "copy")
    assert (tmp_path / "copy.hea").exists()


def test_write_signals_does_not_construct_a_record(tmp_path, monkeypatch):
    """The array writer creates private write state directly."""

    def fail_if_called(*args, **kwargs):
        raise AssertionError("Record constructor was called")

    monkeypatch.setattr(record_module, "Record", fail_if_called)
    wfdb.write_signals(
        tmp_path / "copy",
        np.array([[1], [2], [3]], dtype=np.int16),
        fs=125,
        kind="digital",
        formats="16",
        channel_names=["I"],
        units=["mV"],
        adc_gain=[200.0],
        baseline=[0],
        missing="none",
    )
    assert (tmp_path / "copy.hea").exists()


def test_multi_segment_header_matches_legacy_serializer(tmp_path, monkeypatch):
    """A master header and its segment files remain byte-identical."""

    def write(path):
        segments = []
        for index in range(2):
            segment = wfdb.Record(
                record_name=f"part{index}",
                n_sig=1,
                fs=100,
                sig_len=3,
                sig_name=["I"],
                units=["mV"],
                fmt=["16"],
                adc_gain=[200.0],
                baseline=[0],
                d_signal=np.array([[index], [index + 1], [index + 2]]),
            )
            segment.set_d_features()
            segment.set_defaults()
            segments.append(segment)
        multi = wfdb.MultiRecord(
            record_name="copy",
            n_sig=1,
            fs=100,
            sig_len=6,
            seg_name=[segment.record_name for segment in segments],
            seg_len=[3, 3],
            segments=segments,
            layout="fixed",
        )
        multi.wrsamp(write_dir=str(path.parent))

    outcome, files = _compare_writes(tmp_path, monkeypatch, write)
    assert outcome is None
    assert "copy.hea" in files


@pytest.mark.parametrize("source_path", READABLE_MASTER_HEADERS)
def test_unflattened_sample_master_bytes_match(tmp_path, monkeypatch, source_path):
    """Real master headers, layout segments, and null segments keep their bytes."""
    source = wfdb.read_record(
        source_path, kind="digital", layout="uniform", combine_segments=False
    )
    assert isinstance(source, wfdb.MultiRecord)

    def write(path):
        writable = copy.deepcopy(source)
        writable.record_name = "copy"
        for segment in writable.segments:
            if segment is None or segment.file_name is None:
                continue
            groups = {
                name: f"{segment.record_name}_{index}.dat"
                for index, name in enumerate(dict.fromkeys(segment.file_name))
                if name != "~"
            }
            segment.file_name = [groups.get(name, name) for name in segment.file_name]
        writable.wrsamp(write_dir=str(path.parent))

    outcome, files = _compare_writes(tmp_path, monkeypatch, write)
    assert outcome is None
    assert "copy.hea" in files


def test_incomplete_variable_layout_master_header_bytes_match(tmp_path, monkeypatch):
    """An available master header can be compared without missing segments."""
    source = wfdb.rdheader("sample-data/multi-segment/p000878/p000878-2137-10-26-16-57")
    assert isinstance(source, wfdb.MultiRecord)

    def write(path):
        writable = copy.copy(source)
        writable.record_name = "copy"
        writable.wrheader(write_dir=str(path.parent))

    outcome, files = _compare_writes(tmp_path, monkeypatch, write)
    assert outcome is None
    assert set(files) == {"copy.hea"}


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("record_name", "bad name"),
        ("fs", -1),
        ("sig_len", -1),
        ("fmt", ["invalid", "212"]),
        ("sig_name", [" I", "II"]),
    ],
)
def test_invalid_single_header_errors_match_legacy(tmp_path, monkeypatch, field, value):
    """Invalid record and signal fields fail identically before writing."""

    def write(path):
        record = wfdb.rdheader("sample-data/100")
        record.record_name = "copy"
        setattr(record, field, value)
        record.wrheader(write_dir=str(path.parent))

    outcome, files = _compare_writes(tmp_path, monkeypatch, write)
    assert outcome is not None
    assert files == {}


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("record_name", "bad name"),
        ("fs", -1),
        ("n_seg", -1),
        ("seg_len", [1]),
        ("seg_name", ["bad name"]),
    ],
)
def test_invalid_multi_header_errors_match_legacy(tmp_path, monkeypatch, field, value):
    """Invalid master fields fail identically before writing."""

    def write(path):
        record = wfdb.rdheader("sample-data/multi-segment/041s/041s")
        record.record_name = "copy"
        setattr(record, field, value)
        record.wrheader(write_dir=str(path.parent))

    outcome, files = _compare_writes(tmp_path, monkeypatch, write)
    assert outcome is not None
    assert files == {}
