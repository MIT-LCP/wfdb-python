"""Tests for automatic FLAC signal file splitting in modern writers."""

import zipfile

import fsspec
import numpy as np
import pytest

import wfdb
from tests._legacy_reader import read_mutable_record
from wfdb.io.record import Record, _destination_file_names


def _channel_names(count: int) -> list[str]:
    """Return unique channel names for synthetic records."""
    return [f"ch{index}" for index in range(count)]


def _signal_meta(count: int, adc_gain: float = 200.0) -> dict:
    """Return common channel metadata kwargs for write_signals and add."""
    return {
        "channel_names": _channel_names(count),
        "units": ["mV"] * count,
        "adc_gain": [adc_gain] * count,
        "baseline": [0] * count,
    }


def _write_signals(
    path, values, *, formats="516", kind="digital", fs=100, adc_gain=200.0, **kwargs
):
    """Call wfdb.write_signals with default synthetic channel metadata."""
    n_channels = len(values) if isinstance(values, (list, tuple)) else values.shape[1]
    wfdb.write_signals(
        path,
        values,
        fs=fs,
        kind=kind,
        formats=formats,
        **_signal_meta(n_channels, adc_gain=adc_gain),
        **kwargs,
    )


def _make_record(
    n_channels: int,
    sig_len: int,
    fmt: list[str],
    *,
    file_name=None,
    samps_per_frame=None,
    d_signal=None,
    e_d_signal=None,
) -> Record:
    """Build a digital Record for writer tests."""
    return Record(
        fs=100,
        n_sig=n_channels,
        sig_len=sig_len,
        file_name=file_name,
        fmt=fmt,
        sig_name=_channel_names(n_channels),
        units=["mV"] * n_channels,
        adc_gain=[200.0] * n_channels,
        baseline=[0] * n_channels,
        samps_per_frame=samps_per_frame,
        d_signal=d_signal,
        e_d_signal=e_d_signal,
    )


def _digital_masked(n_frames: int, n_channels: int, fmt: str) -> np.ma.MaskedArray:
    """Build a deterministic masked digital array within a FLAC format range."""
    dtype = {"508": np.int8, "516": np.int16, "524": np.int32}[fmt]
    scale = {"508": 3, "516": 100, "524": 5000}[fmt]
    frames = np.arange(n_frames, dtype=np.int64)[:, None]
    channels = np.arange(n_channels, dtype=np.int64)[None, :]
    if fmt == "508":
        data = ((frames * 7 + channels * 5) % 100 - 50).astype(dtype)
    else:
        data = ((frames - n_frames // 2) * scale + channels * 11).astype(dtype)
    mask = np.zeros((n_frames, n_channels), dtype=bool)
    mask[1 % n_frames, 0] = True
    mask[-1, -1] = True
    return np.ma.array(data, mask=mask)


def _physical_values(n_frames: int, n_channels: int, fmt: str) -> np.ndarray:
    """Build deterministic physical values with exact integer quantization."""
    frames = np.arange(n_frames, dtype=np.float64)[:, None]
    channels = np.arange(n_channels, dtype=np.float64)[None, :]
    if fmt == "508":
        values = ((frames * 7 + channels * 5) % 100 - 50).astype(np.float64)
    else:
        values = (frames - n_frames // 2) * 10.0 + channels
    values[1 % n_frames, 0] = np.nan
    values[-1, -1] = np.nan
    return values


def _expected_dat_files(stem: str, group_sizes: list[int]) -> list[str]:
    """Return expected per-channel signal file names for a sequence of group sizes."""
    if len(group_sizes) == 1:
        return [f"{stem}.dat"] * group_sizes[0]
    result = []
    for index, size in enumerate(group_sizes):
        result.extend([f"{stem}_{index}.dat"] * size)
    return result


def _dat_files_in(directory) -> list[str]:
    """Return sorted .dat file names present in a directory."""
    return sorted(path.name for path in directory.glob("*.dat"))


def _archive_members(archive) -> list[str]:
    """Return sorted file names stored in a .wfdb zip archive."""
    with zipfile.ZipFile(archive) as zf:
        return sorted(zf.namelist())


def _assert_masked_equal(actual, expected):
    """Compare two masked arrays on mask and unmasked values."""
    actual_mask = np.ma.getmaskarray(actual)
    np.testing.assert_array_equal(actual_mask, np.ma.getmaskarray(expected))
    np.testing.assert_array_equal(
        np.asarray(actual)[~actual_mask], np.asarray(expected)[~actual_mask]
    )


def _assert_physical_equal(actual, expected):
    """Compare two float arrays including NaN positions."""
    np.testing.assert_array_equal(np.isnan(actual), np.isnan(expected))
    valid = ~np.isnan(expected)
    np.testing.assert_array_equal(actual[valid], expected[valid])


def _assert_signals_equal(actual, expected, *, kind="digital", layout="uniform"):
    """Compare restored signal values against expected values."""
    compare = _assert_masked_equal if kind == "digital" else _assert_physical_equal
    if layout == "expanded":
        for got, want in zip(actual, expected, strict=True):
            compare(got, want)
    else:
        compare(actual, expected)


def _assert_header_files(path, expected_files, expected_fmts=None):
    """Check signal file names and optional formats in a written header."""
    header = wfdb.read_header(path)
    assert [signal.file_name for signal in header.signals] == expected_files
    if expected_fmts is not None:
        assert [signal.format for signal in header.signals] == expected_fmts


def test_destination_file_names_empty():
    """Zero signals always return an empty file list."""
    assert _destination_file_names(None, "rec", 0) == []
    assert _destination_file_names([], "rec", 0) == []
    assert _destination_file_names(None, "rec", 0, formats=[]) == []
    assert _destination_file_names([], "rec", 0, formats=[], samps_per_frame=[]) == []


@pytest.mark.parametrize("fmt", ["508", "516", "524"])
@pytest.mark.parametrize(
    ("n_channels", "group_sizes"),
    [(1, [1]), (8, [8]), (9, [8, 1]), (16, [8, 8]), (17, [8, 8, 1])],
)
def test_destination_file_names_flac_channel_boundaries(fmt, n_channels, group_sizes):
    """Homogeneous FLAC groups split at the 8-channel boundary."""
    expected = _expected_dat_files("rec", group_sizes)
    formats = [fmt] * n_channels
    assert _destination_file_names(None, "rec", n_channels, formats=formats) == expected
    assert (
        _destination_file_names(
            ["a.dat"] * n_channels, "rec", n_channels, formats=formats
        )
        == expected
    )


def test_destination_file_names_flac_samples_per_frame():
    """FLAC groups split on samples_per_frame changes and treat None as 1."""
    assert _destination_file_names(
        None, "rec", 3, formats=["516"] * 3, samps_per_frame=[1, 2, 1]
    ) == ["rec_0.dat", "rec_1.dat", "rec_2.dat"]
    assert (
        _destination_file_names(
            None, "rec", 11, formats=["516"] * 11, samps_per_frame=[1] * 9 + [2] * 2
        )
        == ["rec_0.dat"] * 8 + ["rec_1.dat"] + ["rec_2.dat"] * 2
    )
    assert _destination_file_names(
        None, "rec", 2, formats=["516", "516"], samps_per_frame=[None, 1]
    ) == ["rec.dat", "rec.dat"]
    assert _destination_file_names(
        None, "rec", 2, formats=["516", "516"], samps_per_frame=[None, 2]
    ) == ["rec_0.dat", "rec_1.dat"]
    assert (
        _destination_file_names(
            None, "rec", 3, formats=["516"] * 3, samps_per_frame=None
        )
        == ["rec.dat"] * 3
    )


def test_destination_file_names_null_signals():
    """Null signal markers stay '~' and do not split non-monotonic groups."""
    assert (
        _destination_file_names(["~"] * 10, "rec", 10, formats=["0"] * 10) == ["~"] * 10
    )
    assert _destination_file_names(
        ["~"] + ["a.dat"] * 9, "rec", 10, formats=["0"] + ["516"] * 9
    ) == ["~"] + ["rec_0.dat"] * 8 + ["rec_1.dat"]
    assert _destination_file_names(
        ["a.dat"] * 9 + ["~"], "rec", 10, formats=["516"] * 9 + ["0"]
    ) == ["rec_0.dat"] * 8 + ["rec_1.dat"] + ["~"]
    assert (
        _destination_file_names(
            ["a.dat"] * 5 + ["~"] + ["a.dat"] * 5,
            "rec",
            11,
            formats=["516"] * 5 + ["0"] + ["516"] * 5,
        )
        == ["rec.dat"] * 5 + ["~"] + ["rec.dat"] * 5
    )


@pytest.mark.parametrize(
    ("file_names", "formats"),
    [
        (["a.dat", "a.dat"], ["16", "516"]),
        (["a.dat", "a.dat"], ["508", "516"]),
        (["a.dat"] * 10, ["516"] * 9 + ["16"]),
    ],
)
def test_destination_file_names_format_conflicts_do_not_split(file_names, formats):
    """Conflicting formats within one explicit file stay grouped for validation."""
    assert _destination_file_names(
        file_names, "rec", len(file_names), formats=formats
    ) == ["rec.dat"] * len(file_names)


def test_destination_file_names_non_monotonic_preserved():
    """Non-monotonic file names keep their original grouping for validation."""
    assert _destination_file_names(
        ["a.dat", "b.dat", "a.dat"], "rec", 3, formats=["516"] * 3
    ) == ["rec_0.dat", "rec_1.dat", "rec_0.dat"]


@pytest.mark.parametrize("kind", ["digital", "physical"])
@pytest.mark.parametrize("fmt", ["508", "516", "524"])
@pytest.mark.parametrize(
    ("n_channels", "group_sizes"),
    [(8, [8]), (9, [8, 1]), (15, [8, 7]), (16, [8, 8])],
)
def test_write_signals_flac_round_trip(tmp_path, kind, fmt, n_channels, group_sizes):
    """write_signals splits digital and physical FLAC records and round-trips."""
    values = (
        _digital_masked(12, n_channels, fmt)
        if kind == "digital"
        else _physical_values(12, n_channels, fmt)
    )
    path = tmp_path / "rec"
    _write_signals(
        path,
        values,
        fs=125,
        kind=kind,
        formats=fmt,
        adc_gain=200.0 if kind == "digital" else 1.0,
    )
    expected_files = _expected_dat_files("rec", group_sizes)
    _assert_header_files(path, expected_files, [fmt] * n_channels)
    assert _dat_files_in(tmp_path) == sorted(set(expected_files))
    assert wfdb.check_record(str(path)) == []
    restored = wfdb.read_record(path, kind=kind, layout="uniform")
    _assert_signals_equal(restored.signals.values, values, kind=kind)


@pytest.mark.parametrize(
    ("spf", "group_sizes"),
    [([1, 2, 1], [1, 1, 1]), ([1] * 9 + [2] * 2, [8, 1, 2])],
)
def test_write_signals_flac_expanded_round_trip(tmp_path, spf, group_sizes):
    """Expanded FLAC records split by samples_per_frame and channel limit."""
    digital = tuple(
        np.ma.array(
            np.arange(8 * factor, dtype=np.int16) + index * 100,
            mask=[pos == 1 for pos in range(8 * factor)],
        )
        for index, factor in enumerate(spf)
    )
    path = tmp_path / "rec"
    _write_signals(path, digital, samples_per_frame=spf)
    expected_files = _expected_dat_files("rec", group_sizes)
    _assert_header_files(path, expected_files)
    assert _dat_files_in(tmp_path) == sorted(set(expected_files))
    assert wfdb.check_record(str(path)) == []
    restored = wfdb.read_record(path, kind="digital", layout="expanded")
    assert restored.signals.samples_per_frame == tuple(spf)
    _assert_signals_equal(restored.signals.values, digital, layout="expanded")


@pytest.mark.parametrize(
    "formats",
    [["16"] + ["516"] * 9, ["508"] * 9 + ["516"] * 9],
)
def test_write_signals_flac_hybrid_formats(tmp_path, formats):
    """Mixed formats in write_signals emit one .dat per channel and round-trip.

    write_signals already assigns one file per channel whenever formats differ,
    so this checks hybrid format round-trip and per-channel file naming.
    """
    n_channels = len(formats)
    values = _digital_masked(10, n_channels, "508").astype(np.int16)
    path = tmp_path / "rec"
    _write_signals(path, values, formats=formats)
    expected_files = [f"rec_{index}.dat" for index in range(n_channels)]
    _assert_header_files(path, expected_files, formats)
    assert _dat_files_in(tmp_path) == sorted(expected_files)
    assert wfdb.check_record(str(path)) == []
    restored = wfdb.read_record(path, kind="digital", layout="uniform")
    _assert_masked_equal(restored.signals.values, values)


@pytest.mark.parametrize(
    ("layout", "expected_dats"),
    [("uniform", ["rec.dat"]), ("expanded", ["rec_0.dat", "rec_1.dat", "rec_2.dat"])],
)
def test_record_data_write_test01_00s_frame_flac(tmp_path, layout, expected_dats):
    """RecordData.write splits expanded FLAC files and keeps uniform in one file."""
    data = wfdb.read_record(
        "sample-data/test01_00s_frame", kind="digital", layout=layout, stop=40
    )
    path = tmp_path / "rec"
    data.write(path, formats="516")
    assert _dat_files_in(tmp_path) == expected_dats
    assert wfdb.check_record(str(path)) == []
    restored = wfdb.read_record(path, kind="digital", layout=layout)
    if layout == "expanded":
        assert restored.signals.samples_per_frame == data.signals.samples_per_frame
    _assert_signals_equal(restored.signals.values, data.signals.values, layout=layout)


@pytest.mark.parametrize("kind", ["digital", "physical"])
@pytest.mark.parametrize(
    ("formats", "group_sizes", "expected_fmts"),
    [
        ("516", [8, 4, 3], ["516"] * 15),
        (["516"] * 12 + ["16"] * 3, [8, 4, 3], ["516"] * 12 + ["16"] * 3),
        (["16"] + ["516"] * 14, [1] * 15, ["16"] + ["516"] * 14),
    ],
)
def test_record_data_write_s0010_re_flac(
    tmp_path, kind, formats, group_sizes, expected_fmts
):
    """RecordData.write splits pure and hybrid FLAC groups for s0010_re."""
    data = wfdb.read_record(
        "sample-data/s0010_re", kind=kind, layout="uniform", stop=50
    )
    path = tmp_path / "rec"
    data.write(path, formats=formats)
    expected_files = _expected_dat_files("rec", group_sizes)
    _assert_header_files(path, expected_files, expected_fmts)
    assert _dat_files_in(tmp_path) == sorted(set(expected_files))
    assert wfdb.check_record(str(path)) == []
    restored = wfdb.read_record(path, kind=kind, layout="uniform")
    _assert_signals_equal(restored.signals.values, data.signals.values, kind=kind)


def test_write_record_forwards_record_data_flac(tmp_path):
    """write_record delegates RecordData writes through FLAC file splitting."""
    data = wfdb.read_record(
        "sample-data/s0010_re", kind="digital", layout="uniform", stop=50
    )
    path = tmp_path / "rec"
    wfdb.write_record(path, data, formats="516")
    _assert_header_files(path, _expected_dat_files("rec", [8, 4, 3]), ["516"] * 15)
    assert _dat_files_in(tmp_path) == ["rec_0.dat", "rec_1.dat", "rec_2.dat"]
    assert wfdb.check_record(str(path)) == []
    restored = wfdb.read_record(path, kind="digital", layout="uniform")
    _assert_masked_equal(restored.signals.values, data.signals.values)


def test_record_flac_none_file_name_splits_without_mutating_record(tmp_path):
    """Record with file_name=None splits 9 FLAC channels without mutating itself."""
    values = np.arange(90, dtype=np.int16).reshape(10, 9)
    record = _make_record(9, 10, ["516"] * 9, file_name=None, d_signal=values)
    for stem, writer in (
        (tmp_path / "fn_rec", lambda target: wfdb.write_record(target, record)),
        (tmp_path / "m_rec", record.write),
    ):
        writer(stem)
        assert record.file_name is None
        _assert_header_files(stem, _expected_dat_files(stem.name, [8, 1]))
        assert wfdb.check_record(str(stem)) == []
        restored = wfdb.read_record(stem, kind="digital", layout="uniform")
        _assert_masked_equal(restored.signals.values, values)


def test_record_flac_eight_channels_single_file(tmp_path):
    """Eight FLAC channels stay in one destination signal file."""
    values = np.arange(80, dtype=np.int16).reshape(10, 8)
    record = _make_record(8, 10, ["516"] * 8, file_name=["a.dat"] * 8, d_signal=values)
    path = tmp_path / "rec"
    wfdb.write_record(path, record)
    assert _dat_files_in(tmp_path) == ["rec.dat"]
    assert wfdb.check_record(str(path)) == []
    restored = wfdb.read_record(path, kind="digital", layout="uniform")
    _assert_masked_equal(restored.signals.values, values)


def test_record_flac_hybrid_explicit_groups(tmp_path):
    """Explicit file groups split only the oversized FLAC group."""
    values = np.arange(100, dtype=np.int16).reshape(10, 10)
    formats = ["16"] + ["516"] * 9
    record = _make_record(
        10, 10, formats, file_name=["a.dat"] + ["b.dat"] * 9, d_signal=values
    )
    path = tmp_path / "rec"
    wfdb.write_record(path, record)
    _assert_header_files(path, _expected_dat_files("rec", [1, 8, 1]), formats)
    assert _dat_files_in(tmp_path) == ["rec_0.dat", "rec_1.dat", "rec_2.dat"]
    assert wfdb.check_record(str(path)) == []
    restored = wfdb.read_record(path, kind="digital", layout="uniform")
    _assert_masked_equal(restored.signals.values, values)


@pytest.mark.parametrize(
    ("samps_per_frame", "expected_dats"),
    [([None, 1], ["rec.dat"]), ([None, 2], ["rec_0.dat", "rec_1.dat"])],
)
def test_record_flac_expanded_none_samps_per_frame(
    tmp_path, samps_per_frame, expected_dats
):
    """None in Record.samps_per_frame behaves as 1 when splitting FLAC channels."""
    e_d_signal = [
        np.arange(6, dtype=np.int16),
        np.arange(6 * samps_per_frame[1], dtype=np.int16) + 20,
    ]
    record = _make_record(
        2, 6, ["516", "516"], samps_per_frame=samps_per_frame, e_d_signal=e_d_signal
    )
    path = tmp_path / "rec"
    wfdb.write_record(path, record)
    assert _dat_files_in(tmp_path) == expected_dats
    assert wfdb.check_record(str(path)) == []
    restored = wfdb.read_record(path, kind="digital", layout="expanded")
    _assert_signals_equal(restored.signals.values, e_d_signal, layout="expanded")


@pytest.mark.parametrize(
    ("file_name", "fmt", "match"),
    [
        (["a.dat", "a.dat"], ["16", "516"], "same fmt"),
        (["a.dat", "a.dat"], ["508", "516"], "same fmt"),
        (None, ["16"] + ["516"] * 9, "same fmt"),
        (["a.dat", "b.dat", "a.dat"], ["516"] * 3, "must be consecutive"),
        (["a.dat"] * 9 + ["~"], ["516"] * 9 + ["0"], "null signals"),
    ],
)
def test_record_flac_rejections_leave_dir_empty(tmp_path, file_name, fmt, match):
    """Invalid Record file and format combinations fail before creating files."""
    n_channels = len(fmt)
    record = _make_record(
        n_channels,
        4,
        fmt,
        file_name=file_name,
        d_signal=np.arange(4 * n_channels, dtype=np.int16).reshape(4, n_channels),
    )
    with pytest.raises(ValueError, match=match):
        wfdb.write_record(tmp_path / "rec", record)
    assert list(tmp_path.iterdir()) == []


def test_wfdb_archive_write_signals_flac(tmp_path):
    """write_signals writes split FLAC signal files into a .wfdb archive."""
    values = _digital_masked(10, 10, "516")
    archive = tmp_path / "rec.wfdb"
    _write_signals(archive, values)
    assert _archive_members(archive) == ["rec.hea", "rec_0.dat", "rec_1.dat"]
    assert wfdb.check_record(str(archive)) == []
    restored = wfdb.read_record(archive, kind="digital", layout="uniform")
    _assert_masked_equal(restored.signals.values, values)


def test_wfdb_archive_record_data_expanded_flac(tmp_path):
    """RecordData.write stores split expanded FLAC files inside a .wfdb archive."""
    data = wfdb.read_record(
        "sample-data/test01_00s_frame", kind="digital", layout="expanded", stop=40
    )
    archive = tmp_path / "frame.wfdb"
    data.write(archive, formats="516")
    assert _archive_members(archive) == [
        "frame.hea",
        "frame_0.dat",
        "frame_1.dat",
        "frame_2.dat",
    ]
    assert wfdb.check_record(str(archive)) == []
    restored = wfdb.read_record(archive, kind="digital", layout="expanded")
    _assert_signals_equal(
        restored.signals.values, data.signals.values, layout="expanded"
    )


def test_wfdb_archive_write_record_flac(tmp_path):
    """write_record stores split Record FLAC files inside a .wfdb archive."""
    values = np.arange(90, dtype=np.int16).reshape(10, 9)
    record = _make_record(9, 10, ["516"] * 9, d_signal=values)
    archive = tmp_path / "rec_obj.wfdb"
    wfdb.write_record(archive, record)
    assert _archive_members(archive) == [
        "rec_obj.hea",
        "rec_obj_0.dat",
        "rec_obj_1.dat",
    ]
    assert wfdb.check_record(str(archive)) == []
    restored = wfdb.read_record(archive, kind="digital", layout="uniform")
    _assert_masked_equal(restored.signals.values, values)


def test_memory_cloud_flac_split(tmp_path):
    """write_signals uploads split FLAC files to a memory:// destination."""
    values = _digital_masked(10, 10, "516")
    memory = fsspec.filesystem("memory")
    root = f"/flac-split/{tmp_path.name}"
    stem = f"memory://{root.lstrip('/')}/rec"
    try:
        _write_signals(stem, values)
        created = sorted(
            path.rsplit("/", 1)[-1] for path in memory.ls(root, detail=False)
        )
        assert created == ["rec.hea", "rec_0.dat", "rec_1.dat"]
        _assert_header_files(stem, _expected_dat_files("rec", [8, 2]), ["516"] * 10)
        restored = wfdb.read_record(stem, kind="digital", layout="uniform")
        _assert_masked_equal(restored.signals.values, values)
    finally:
        if memory.exists(root):
            memory.rm(root, recursive=True)


@pytest.mark.parametrize("archive", [False, True])
def test_segmented_record_writer_flac_ten_channels(tmp_path, archive):
    """SegmentedRecordWriter splits 10-channel FLAC segments locally and in archives."""
    values = np.arange(100, dtype=np.int16).reshape(10, 10)
    target = tmp_path / ("rec.wfdb" if archive else "rec")
    with wfdb.SegmentedRecordWriter(target, fs=100, formats="516") as writer:
        writer.add(values, kind="digital", missing="none", **_signal_meta(10))
    if archive:
        members = _archive_members(target)
        assert "rec_0001_0.dat" in members
        assert "rec_0001_1.dat" in members
    else:
        assert _dat_files_in(tmp_path) == ["rec_0001_0.dat", "rec_0001_1.dat"]
    assert wfdb.check_record(str(target)) == []
    restored = wfdb.read_record(target, kind="digital", layout="uniform")
    _assert_masked_equal(restored.signals.values, values)


def test_segmented_record_writer_flac_expanded(tmp_path):
    """SegmentedRecordWriter splits expanded FLAC segments by samples_per_frame."""
    values = [
        np.arange(8, dtype=np.int16),
        np.arange(16, dtype=np.int16) + 100,
        np.arange(8, dtype=np.int16) + 200,
    ]
    target = tmp_path / "rec"
    with wfdb.SegmentedRecordWriter(target, fs=100, formats="516") as writer:
        writer.add(
            values,
            kind="digital",
            samples_per_frame=[1, 2, 1],
            missing="none",
            **_signal_meta(3),
        )
    assert _dat_files_in(tmp_path) == [
        "rec_0001_0.dat",
        "rec_0001_1.dat",
        "rec_0001_2.dat",
    ]
    assert wfdb.check_record(str(target)) == []
    restored = wfdb.read_record(target, kind="digital", layout="expanded")
    assert restored.signals.samples_per_frame == (1, 2, 1)
    _assert_signals_equal(restored.signals.values, values, layout="expanded")


def test_segmented_record_writer_flac_hybrid_record_data(tmp_path):
    """SegmentedRecordWriter splits the oversized FLAC group in hybrid RecordData."""
    formats = ["516"] * 12 + ["16"] * 3
    sample = wfdb.read_record(
        "sample-data/s0010_re", kind="digital", layout="uniform", stop=30
    )
    target = tmp_path / "hybrid_data"
    with wfdb.SegmentedRecordWriter(target, fs=1000, formats=formats) as writer:
        writer.add(sample)
    _assert_header_files(
        tmp_path / "hybrid_data_0001",
        _expected_dat_files("hybrid_data_0001", [8, 4, 3]),
        formats,
    )
    assert _dat_files_in(tmp_path) == [
        "hybrid_data_0001_0.dat",
        "hybrid_data_0001_1.dat",
        "hybrid_data_0001_2.dat",
    ]
    assert wfdb.check_record(str(target)) == []
    restored = wfdb.read_record(target, kind="digital", layout="uniform")
    _assert_masked_equal(restored.signals.values, sample.signals.values)


def test_write_segments_converts_ten_channels_to_flac(tmp_path):
    """write_segments splits each 10-channel segment when converting to FLAC."""
    seg1 = np.arange(60, dtype=np.int16).reshape(6, 10)
    seg2 = np.arange(60, 120, dtype=np.int16).reshape(6, 10)
    source = tmp_path / "src"
    with wfdb.SegmentedRecordWriter(source, fs=100, formats="16") as writer:
        for chunk in (seg1, seg2):
            writer.add(chunk, kind="digital", missing="none", **_signal_meta(10))
    segmented = wfdb.read_segments(source, kind="digital", layout="uniform")
    dest_dir = tmp_path / "dest"
    dest_dir.mkdir()
    dest = dest_dir / "flac_seg"
    wfdb.write_segments(dest, segmented, formats="516")
    assert _dat_files_in(dest_dir) == [
        "flac_seg_0001_0.dat",
        "flac_seg_0001_1.dat",
        "flac_seg_0002_0.dat",
        "flac_seg_0002_1.dat",
    ]
    assert wfdb.check_record(str(dest)) == []
    restored = wfdb.read_record(dest, kind="digital", layout="uniform")
    _assert_masked_equal(restored.signals.values, np.vstack([seg1, seg2]))


def test_flattened_record_divergent_format_resolves_before_split(tmp_path):
    """Flattened Record resolves mismatched formats to 32 before file splitting."""
    source = tmp_path / "multi"
    seg1 = np.arange(40, dtype=np.float64).reshape(4, 10) * 0.01
    seg2 = np.arange(40, 80, dtype=np.float64).reshape(4, 10) * 0.01
    with wfdb.SegmentedRecordWriter(source, fs=100) as writer:
        writer.add(
            seg1, kind="physical", formats=["516"] * 9 + ["16"], **_signal_meta(10)
        )
        writer.add(
            seg2, kind="physical", formats=["516"] * 9 + ["24"], **_signal_meta(10)
        )
    flattened = read_mutable_record(source, kind="physical", layout="uniform")

    def write_and_check(subdir: str, group_sizes: list[int], *, check: bool = False):
        out_dir = tmp_path / subdir
        out_dir.mkdir()
        out = out_dir / "rec"
        wfdb.write_record(out, flattened)
        expected = _expected_dat_files("rec", group_sizes)
        _assert_header_files(out, expected, ["32"] * 10)
        assert _dat_files_in(out_dir) == sorted(set(expected))
        if check:
            assert wfdb.check_record(str(out)) == []

    write_and_check("out", [10], check=True)

    # With a partial FLAC format list, _apply_flattened_write_fields must resolve
    # fmt to ["32"] * 10 before FLAC splitting inspects the 9-channel run.
    flattened.fmt = ["516"] * 9 + [None]
    flattened.adc_res = [16] * 10
    write_and_check("out_partial", [10])

    flattened.file_name = ["a.dat"] * 9 + ["b.dat"]
    write_and_check("out_grouped", [9, 1])


def test_flattened_record_data_write_flac_splits(tmp_path):
    """Flattened multi-segment RecordData splits into 8 + 2 FLAC files."""
    seg1 = np.arange(50, dtype=np.int16).reshape(5, 10)
    seg2 = np.arange(50, 100, dtype=np.int16).reshape(5, 10)
    source = tmp_path / "multi"
    with wfdb.SegmentedRecordWriter(source, fs=100, formats="16") as writer:
        for chunk in (seg1, seg2):
            writer.add(chunk, kind="digital", missing="none", **_signal_meta(10))
    data = wfdb.read_record(source, kind="digital", layout="uniform")
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    out = out_dir / "rec"
    data.write(out, formats="516")
    _assert_header_files(out, _expected_dat_files("rec", [8, 2]), ["516"] * 10)
    assert _dat_files_in(out_dir) == ["rec_0.dat", "rec_1.dat"]
    assert wfdb.check_record(str(out)) == []
    restored = wfdb.read_record(out, kind="digital", layout="uniform")
    _assert_masked_equal(restored.signals.values, np.vstack([seg1, seg2]))


def test_flac_split_warns_when_replacing_existing_signal_file(tmp_path):
    """Overwriting an unowned split target file warns with the split file name."""
    (tmp_path / "rec_1.dat").write_bytes(b"existing")
    values = np.arange(90, dtype=np.int16).reshape(10, 9)
    with pytest.warns(UserWarning, match="replaces existing signal files rec_1.dat"):
        _write_signals(tmp_path / "rec", values, missing="none")


def test_flac_split_prevalidation_error_leaves_dir_empty(tmp_path):
    """Out-of-range samples fail before split FLAC files or headers are created."""
    values = np.zeros((4, 9), dtype=np.int32)
    values[0, 8] = 40000
    with pytest.raises(ValueError, match="valid range"):
        _write_signals(tmp_path / "rec", values, missing="none")
    assert list(tmp_path.iterdir()) == []


def test_non_flac_regression_layouts(tmp_path):
    """Non-FLAC writers keep their existing signal file grouping."""
    for name, values, kwargs, expected_dats in (
        ("u12", np.zeros((4, 12), dtype=np.int16), {"formats": "16"}, ["rec.dat"]),
        (
            "exp",
            [
                np.zeros(4, dtype=np.int16),
                np.zeros(8, dtype=np.int16),
                np.zeros(4, dtype=np.int16),
            ],
            {"formats": "16", "samples_per_frame": [1, 2, 1]},
            ["rec.dat"],
        ),
        (
            "mix",
            np.zeros((4, 3), dtype=np.int16),
            {"formats": ["16", "16", "212"]},
            ["rec_0.dat", "rec_1.dat", "rec_2.dat"],
        ),
    ):
        subdir = tmp_path / name
        subdir.mkdir()
        _write_signals(subdir / "rec", values, missing="none", **kwargs)
        assert _dat_files_in(subdir) == expected_dats

    dir_s0010 = tmp_path / "s0010"
    dir_s0010.mkdir()
    s0010 = wfdb.read_record(
        "sample-data/s0010_re", kind="digital", layout="uniform", stop=20
    )
    s0010.write(dir_s0010 / "rec", formats="16")
    _assert_header_files(dir_s0010 / "rec", _expected_dat_files("rec", [12, 3]))
    assert _dat_files_in(dir_s0010) == ["rec_0.dat", "rec_1.dat"]

    dir_frame = tmp_path / "frame"
    dir_frame.mkdir()
    frame = wfdb.read_record(
        "sample-data/test01_00s_frame", kind="digital", layout="expanded", stop=20
    )
    frame.write(dir_frame / "rec", formats="16")
    assert _dat_files_in(dir_frame) == ["rec.dat"]
