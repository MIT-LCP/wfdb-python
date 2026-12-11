import zipfile
from pathlib import Path

import fsspec
import numpy as np
import pandas as pd
import pytest

import wfdb
from tests._legacy_reader import read_mutable_record
from tests.test_url import DummyHTTPServer
from wfdb.io import _cloud
from wfdb.io.archive import WFDBArchive, create_archive

SAMPLE_DATA = Path("sample-data")


@pytest.fixture
def memory_fs():
    """Provide the in-memory filesystem and remove the test files afterwards."""
    fs = fsspec.filesystem("memory")
    yield fs
    if fs.exists("/wfdb-test"):
        fs.rm("/wfdb-test", recursive=True)


def upload(fs, pattern):
    """Copy the sample files that match a pattern to the in-memory filesystem."""
    for path in SAMPLE_DATA.glob(pattern):
        if path.is_file():
            name = path.relative_to(SAMPLE_DATA).as_posix()
            fs.pipe(f"/wfdb-test/{name}", path.read_bytes())


def test_read_remote_archive(memory_fs, tmp_path):
    """Record, header, signals, and annotations read from a cloud archive."""
    archive_path = tmp_path / "100.wfdb"
    create_archive(
        [SAMPLE_DATA / "100.hea", SAMPLE_DATA / "100.dat", SAMPLE_DATA / "100.atr"],
        archive_path,
    )
    memory_fs.pipe("/wfdb-test/100.wfdb", archive_path.read_bytes())
    uri = "memory://wfdb-test/100.wfdb"

    expected = wfdb.rdrecord(archive_path, sampfrom=100, sampto=200)
    record = wfdb.rdrecord(uri, sampfrom=100, sampto=200)
    np.testing.assert_array_equal(record.p_signal, expected.p_signal)
    assert wfdb.read_header(uri) == wfdb.read_header(archive_path)

    signals = wfdb.read_record(uri, start=100, stop=200, layout="uniform")
    np.testing.assert_array_equal(signals.signals.values, expected.p_signal)
    modern_record = read_mutable_record(uri, layout="uniform", start=100, stop=200)
    np.testing.assert_array_equal(modern_record.p_signal, expected.p_signal)

    annotation = wfdb.read_annotations(uri, annotator="atr", stop=1000)
    expected_annotation = wfdb.rdann(archive_path, "atr", sampto=1000)
    np.testing.assert_array_equal(annotation.sample, expected_annotation.sample)
    assert annotation.symbol == expected_annotation.symbol


def test_remote_archive_read_is_partial(memory_fs, tmp_path, monkeypatch):
    """A short signal window does not read the entire remote archive."""
    archive_path = tmp_path / "100.wfdb"
    create_archive([SAMPLE_DATA / "100.hea", SAMPLE_DATA / "100.dat"], archive_path)
    memory_fs.pipe("/wfdb-test/100.wfdb", archive_path.read_bytes())
    uri = "memory://wfdb-test/100.wfdb"

    class CountedFile:
        def __init__(self, source):
            self.source = source
            self.bytes_read = 0
            self.was_closed = False

        def read(self, size=-1):
            data = self.source.read(size)
            self.bytes_read += len(data)
            return data

        def __getattr__(self, name):
            return getattr(self.source, name)

        def close(self):
            self.was_closed = True
            self.source.close()

    opened = []

    def open_counted(path):
        counted = CountedFile(memory_fs.open(path, "rb"))
        opened.append(counted)
        return counted

    monkeypatch.setattr("wfdb.io._coreio._open_input_file", open_counted)
    record = wfdb.rdrecord(uri, sampfrom=100, sampto=200)

    assert record.p_signal.shape == (100, 2)
    assert len(opened) == 1
    assert opened[0].bytes_read < archive_path.stat().st_size // 2
    assert opened[0].was_closed


def test_read_http_archive_with_ranges(tmp_path):
    """HTTP archives use byte ranges, including signed-style URL queries."""
    pytest.importorskip("aiohttp")
    archive_path = tmp_path / "100.wfdb"
    create_archive([SAMPLE_DATA / "100.hea", SAMPLE_DATA / "100.dat"], archive_path)
    with zipfile.ZipFile(archive_path, "a") as archive:
        archive.writestr("padding.bin", bytes(16 * 1024 * 1024))
    remote_path = "/100.wfdb?token=demo"

    with DummyHTTPServer(
        {remote_path: archive_path.read_bytes()}, allow_gzip=False
    ) as server:
        uri = server.url(remote_path)
        record = read_mutable_record(uri, layout="uniform", start=100, stop=200)
        assert wfdb.read_header(uri).record_name == "100"

    expected = read_mutable_record(archive_path, layout="uniform", start=100, stop=200)
    np.testing.assert_array_equal(record.p_signal, expected.p_signal)
    assert server.ranges
    assert all(request is not None for request in server.ranges)
    assert server.bytes_served < 2 * 1024 * 1024


def test_http_archive_requires_ranges(tmp_path):
    """An HTTP server without byte ranges gives a useful error."""
    pytest.importorskip("aiohttp")
    archive_path = tmp_path / "100.wfdb"
    create_archive([SAMPLE_DATA / "100.hea", SAMPLE_DATA / "100.dat"], archive_path)

    with DummyHTTPServer(
        {"/100.wfdb": archive_path.read_bytes()},
        allow_gzip=False,
        allow_range=False,
    ) as server:
        with pytest.raises(ValueError, match="range requests"):
            read_mutable_record(server.url("100.wfdb"), layout="uniform", stop=100)


def test_read_remote_multi_segment_archive(memory_fs, tmp_path):
    """A remote archive resolves its segment headers and signal files."""
    directory = SAMPLE_DATA / "multi-segment/fixed1"
    archive_path = tmp_path / "v102s.wfdb"
    create_archive(list(directory.iterdir()), archive_path)
    memory_fs.pipe("/wfdb-test/v102s.wfdb", archive_path.read_bytes())
    uri = "memory://wfdb-test/v102s.wfdb"

    expected = read_mutable_record(archive_path, layout="uniform", stop=100)
    result = read_mutable_record(uri, layout="uniform", stop=100)
    np.testing.assert_array_equal(result.p_signal, expected.p_signal)
    headers = wfdb.read_multi_segment_headers(uri)
    assert headers.main_header.record_name == "v102s"
    assert wfdb.read_header(uri, segment="v102s_1").record_name == "v102s_1"


def test_invalid_remote_archive(memory_fs):
    """An invalid remote ZIP reports the archive path."""
    memory_fs.pipe("/wfdb-test/bad.wfdb", b"not a ZIP archive")
    with pytest.raises(ValueError, match="Not a valid WFDB archive"):
        wfdb.read_header("memory://wfdb-test/bad.wfdb")


@pytest.mark.parametrize(
    ("record_name", "pattern", "kwargs"),
    [
        pytest.param("100", "100.*", {"sampto": 1000}, id="format-212"),
        pytest.param("100", "100.*", {"sampfrom": 500, "sampto": 1000}, id="sampfrom"),
        pytest.param("flacformats", "flacformats.*", {}, id="flac"),
        pytest.param("s0010_re", "s0010_re.*", {"sampto": 100}, id="multiple-dat"),
        pytest.param(
            "multi-segment/fixed1/v102s",
            "multi-segment/fixed1/*",
            {"sampto": 1000},
            id="multi-segment-fixed",
        ),
        pytest.param(
            "multi-segment/041s/041s",
            "multi-segment/041s/*",
            {"sampto": 1000},
            id="multi-segment-variable",
        ),
    ],
)
def test_rdrecord(memory_fs, record_name, pattern, kwargs):
    upload(memory_fs, pattern)

    record = wfdb.rdrecord(f"memory://wfdb-test/{record_name}", **kwargs)

    expected = wfdb.rdrecord(str(SAMPLE_DATA / record_name), **kwargs)
    assert record.sig_name == expected.sig_name
    np.testing.assert_array_equal(record.p_signal, expected.p_signal)


def test_rdheader(memory_fs):
    upload(memory_fs, "100.*")

    header = wfdb.rdheader("memory://wfdb-test/100")

    assert header.sig_name == wfdb.rdheader("sample-data/100").sig_name


def test_read_multi_segment_headers_from_memory(memory_fs):
    """Cloud paths resolve the channel-defining header beside the main one."""
    source = SAMPLE_DATA / "multi-segment/s25047"
    name = "s25047-2704-05-04-10-44"
    directory = "/wfdb-test/multi-segment/s25047"
    for header in (name, "3234460_layout"):
        memory_fs.pipe(
            f"{directory}/{header}.hea", (source / f"{header}.hea").read_bytes()
        )

    headers = wfdb.read_multi_segment_headers(
        f"memory://{directory.lstrip('/')}/{name}"
    )

    assert headers.signal_reference.name == "3234460_layout"
    assert [signal.name for signal in headers.signal_header.signals] == [
        "II",
        "V",
        "ABP",
    ]


def test_rdann(memory_fs):
    upload(memory_fs, "100.*")

    annotation = wfdb.rdann("memory://wfdb-test/100", "atr")

    expected = wfdb.rdann("sample-data/100", "atr")
    np.testing.assert_array_equal(annotation.sample, expected.sample)
    assert annotation.symbol == expected.symbol


@pytest.mark.parametrize("uri", ["memory://100", "memory:///100"])
def test_record_without_directory(uri):
    fs = fsspec.filesystem("memory")
    names = ["100.hea", "100.dat"]
    for name in names:
        fs.pipe(f"/{name}", (SAMPLE_DATA / name).read_bytes())

    try:
        header = wfdb.rdheader(uri)
        record = wfdb.rdrecord(uri, sampto=1000)
    finally:
        for name in names:
            fs.rm(f"/{name}")

    expected = wfdb.rdrecord("sample-data/100", sampto=1000)
    assert header.sig_name == expected.sig_name
    np.testing.assert_array_equal(record.p_signal, expected.p_signal)


def test_missing_file(memory_fs):
    upload(memory_fs, "100.*")

    with pytest.raises(FileNotFoundError):
        wfdb.rdrecord("memory://wfdb-test/nonexistent")


def test_iter_dataframes(memory_fs):
    upload(memory_fs, "100.hea")
    upload(memory_fs, "100.dat")

    chunks = list(wfdb.iter_dataframes("memory://wfdb-test/100", chunk_size=6, stop=14))
    expected = wfdb.rdrecord("sample-data/100", sampto=14).to_dataframe()
    pd.testing.assert_frame_equal(pd.concat(chunks), expected)


def test_iter_dataframes_reuses_remote_headers(memory_fs, monkeypatch):
    from wfdb.io import record

    upload(memory_fs, "multi-segment/p000878/*")
    name = "p000878-2137-10-26-16-57"
    uri = f"memory://wfdb-test/multi-segment/p000878/{name}"
    opened_headers = []
    open_file = record._fsspec_open

    def track_header(path, mode="rb", **kwargs):
        if path.endswith(".hea"):
            opened_headers.append(path)
        return open_file(path, mode, **kwargs)

    monkeypatch.setattr(record, "_fsspec_open", track_header)
    chunks = list(wfdb.iter_dataframes(uri, chunk_size=750, stop=7500))

    assert len(chunks) == 10
    assert len(opened_headers) == len(set(opened_headers)) == 4
    expected = wfdb.rdrecord(
        f"sample-data/multi-segment/p000878/{name}", sampto=7500
    ).to_dataframe()
    pd.testing.assert_frame_equal(pd.concat(chunks), expected)

    # Separate rdrecord calls still read their own headers.
    for _ in range(2):
        wfdb.rdrecord(uri, sampfrom=3745, sampto=3755)
    assert opened_headers.count(f"{uri}.hea") == 3


@pytest.mark.parametrize("selection", [{"channels": [0]}, {"channel_names": ["PLETH"]}])
def test_digital_iterator_marks_missing_requested_channels(
    memory_fs, monkeypatch, selection
):
    from wfdb.io import record

    upload(memory_fs, "multi-segment/p000878/*")
    name = "p000878-2137-10-26-16-57"
    uri = f"memory://wfdb-test/multi-segment/p000878/{name}"
    opened_headers = []
    open_file = record._fsspec_open

    def track_header(path, mode="rb", **kwargs):
        if path.endswith(".hea"):
            opened_headers.append(path)
        return open_file(path, mode, **kwargs)

    monkeypatch.setattr(record, "_fsspec_open", track_header)
    chunks = wfdb.iter_dataframes(uri, 1000, stop=7500, kind="digital", **selection)
    first = next(chunks)

    assert pd.isna(first.iloc[0, 0])
    assert f"{uri.rsplit('/', 1)[0]}/3269321_0001.hea" not in opened_headers
    assert f"{uri.rsplit('/', 1)[0]}/3269321_0002.hea" not in opened_headers

    actual = pd.concat([first, *chunks])
    expected = pd.concat(
        wfdb.iter_dataframes(
            f"sample-data/multi-segment/p000878/{name}",
            1000,
            stop=7500,
            kind="digital",
            **selection,
        )
    )
    pd.testing.assert_frame_equal(actual, expected)
    remote_headers = [path for path in opened_headers if path.startswith("memory://")]
    assert len(remote_headers) == len(set(remote_headers)) == 4


def test_wrsamp_to_cloud(memory_fs):
    signal = np.array([[0], [1], [-1], [2]], dtype=np.int16)
    wfdb.wrsamp(
        "cloud_record",
        fs=100,
        units=["mV"],
        sig_name=["ECG"],
        d_signal=signal,
        fmt=["16"],
        adc_gain=[200],
        baseline=[0],
        write_dir="memory://wfdb-test/subdir",
    )

    assert memory_fs.exists("/wfdb-test/subdir/cloud_record.hea")
    assert memory_fs.exists("/wfdb-test/subdir/cloud_record.dat")
    result = wfdb.rdrecord("memory://wfdb-test/subdir/cloud_record", physical=False)
    np.testing.assert_array_equal(result.d_signal, signal)


def test_record_wrsamp_to_cloud(memory_fs):
    record = wfdb.rdrecord("sample-data/100", sampto=100, physical=False)
    record.record_name = "cloud_copy"
    record.file_name = ["cloud_copy.dat"] * record.n_sig
    record.wrsamp(write_dir="memory://wfdb-test")

    result = wfdb.rdrecord("memory://wfdb-test/cloud_copy", physical=False)
    np.testing.assert_array_equal(result.d_signal, record.d_signal)


def test_multi_record_wrsamp_to_cloud(memory_fs, monkeypatch):
    source = "sample-data/multi-segment/fixed1/v102s"
    record = wfdb.rdrecord(source, sampto=1000, m2s=False, physical=False)
    uploaded = []
    open_file = _cloud._fsspec_open

    def record_upload(path, mode="rb", **kwargs):
        if mode == "wb":
            uploaded.append(path)
        return open_file(path, mode, **kwargs)

    monkeypatch.setattr(_cloud, "_fsspec_open", record_upload)
    record.wrsamp(write_dir="memory://wfdb-test/multi")

    assert set(uploaded) == {
        "memory://wfdb-test/multi/v102s.dat",
        "memory://wfdb-test/multi/v102s_1.hea",
        "memory://wfdb-test/multi/v102s.hea",
    }
    assert uploaded[-1] == "memory://wfdb-test/multi/v102s.hea"
    assert memory_fs.exists("/wfdb-test/multi/v102s.hea")
    assert memory_fs.exists("/wfdb-test/multi/v102s_1.hea")
    result = wfdb.rdrecord("memory://wfdb-test/multi/v102s", physical=False)
    expected = wfdb.rdrecord(source, sampto=1000, physical=False)
    np.testing.assert_array_equal(result.d_signal, expected.d_signal)


def test_wrann_to_cloud(memory_fs):
    annotation = wfdb.rdann("sample-data/100", "atr")
    annotation.record_name = "cloud_annotation"
    annotation.wrann(write_fs=True, write_dir="memory://wfdb-test/annotations")

    result = wfdb.rdann("memory://wfdb-test/annotations/cloud_annotation", "atr")
    np.testing.assert_array_equal(result.sample, annotation.sample)
    assert result.symbol == annotation.symbol
    assert result.fs == annotation.fs


def test_wrann_gateway_to_cloud(memory_fs):
    wfdb.wrann(
        "gateway",
        "atr",
        np.array([10, 20]),
        symbol=["N", "V"],
        write_dir="memory://wfdb-test",
    )

    result = wfdb.rdann("memory://wfdb-test/gateway", "atr")
    assert result.sample.tolist() == [10, 20]
    assert result.symbol == ["N", "V"]


def test_cloud_write_validation_does_not_publish(memory_fs):
    record = wfdb.rdrecord("sample-data/100", sampto=10, physical=False)
    record.record_name = "invalid"
    record.fmt = ["invalid"] * record.n_sig

    with pytest.raises((ValueError, TypeError)):
        record.wrsamp(write_dir="memory://wfdb-test")

    assert not memory_fs.exists("/wfdb-test/invalid.hea")


def test_cloud_write_warns_when_replacing_another_records_signal(memory_fs):
    record = wfdb.rdrecord("sample-data/100", sampto=10, physical=False)
    record.record_name = "copy"
    memory_fs.pipe("/wfdb-test/100.dat", b"original")

    with pytest.warns(UserWarning, match="replaces existing signal files"):
        record.wrsamp(write_dir="memory://wfdb-test")


def test_physionet_write_is_rejected(monkeypatch):
    with pytest.raises(ValueError, match="physionet://"):
        wfdb.wrann(
            "test",
            "atr",
            np.array([1]),
            symbol=["N"],
            write_dir="physionet://mitdb",
        )

    record = wfdb.rdrecord("sample-data/100", sampto=10, physical=False)

    def unexpected_lookup(write_dir):
        pytest.fail("PhysioNet was queried before the write was rejected")

    monkeypatch.setattr(record, "_warn_about_replacing_other_files", unexpected_lookup)
    with pytest.raises(ValueError, match="physionet://"):
        record.wrsamp(write_dir="physionet://mitdb")


def test_cloud_archive_write_is_rejected(memory_fs):
    record = wfdb.rdrecord("sample-data/100", sampto=10, physical=False)
    with pytest.raises(ValueError, match="archives to cloud storage"):
        record.wrsamp(wfdb_archive="memory://wfdb-test/100.wfdb")


def test_cloud_write_dir_with_open_archive_is_rejected(tmp_path):
    record = wfdb.rdrecord("sample-data/100", sampto=10, physical=False)
    with pytest.raises(ValueError, match="cloud write_dir is unused"):
        with WFDBArchive(tmp_path / "100.wfdb", mode="w") as archive:
            record.wrsamp(write_dir="memory://wfdb-test", wfdb_archive=archive)
