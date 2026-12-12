"""Tests for reading records and annotations with physionet:// URIs."""

import importlib
import io
import shutil
import warnings
from pathlib import Path

import fsspec
import numpy as np
import pytest
import requests

import wfdb
from wfdb.io.convert.edf import rdedfann, read_edf
from wfdb.io.convert.wav import read_wav

pytest.importorskip("physionet")

SAMPLE_DATA = Path("sample-data")


@pytest.mark.parametrize(
    ("reader", "path", "kwargs"),
    [
        (wfdb.rdrecord, "memory://records/100", {}),
        (wfdb.rdheader, "memory://records/100", {}),
        (wfdb.rdsamp, "memory://records/100", {}),
        (wfdb.rdann, "memory://records/100", {"extension": "atr"}),
        (read_edf, "memory://records/100.edf", {}),
        (rdedfann, "memory://records/100.edf", {}),
        (read_wav, "memory://records/100.wav", {}),
    ],
)
def test_uri_and_pn_dir_cannot_be_combined(reader, path, kwargs):
    """Legacy readers reject an ambiguous URI and pn_dir before lookup."""
    with pytest.raises(ValueError, match="pn_dir cannot be used with a URI"):
        reader(path, pn_dir="nonexistentdb", **kwargs)


@pytest.mark.parametrize(
    ("reader", "kwargs"),
    [
        (wfdb.read_header, {}),
        (wfdb.read_multi_segment_headers, {}),
        (wfdb.read_record, {"layout": "uniform"}),
        (wfdb.iter_dataframes, {"chunk_size": 10}),
        (wfdb.read_annotations, {"annotator": "atr"}),
    ],
)
def test_modern_readers_do_not_accept_pn_dir(reader, kwargs):
    """New readers require a complete path or URI."""
    with pytest.raises(TypeError, match="unexpected keyword argument 'pn_dir'"):
        reader("missing", pn_dir="mitdb", **kwargs)


@pytest.fixture
def physionet_cache(tmp_path, monkeypatch):
    """A physionet package cache, with a fresh filesystem for each test."""
    cache = tmp_path / "cache"
    monkeypatch.setenv("PHYSIONET_CACHE", str(cache))
    fsspec.filesystem("physionet").clear_instance_cache()
    yield cache
    fsspec.filesystem("physionet").clear_instance_cache()


@pytest.fixture
def offline(monkeypatch):
    """Fail any request that is made."""

    def refuse(session, request, **kwargs):
        raise AssertionError(f"Unexpected request: {request.method} {request.url}")

    monkeypatch.setattr(requests.Session, "send", refuse)


def cache_sample_files(cache, project, names, folder=SAMPLE_DATA):
    """Copy sample files into the cache, as if physionet had downloaded them."""
    target = cache / "physionet.org" / project / "1.0"
    target.mkdir(parents=True, exist_ok=True)
    for name in names:
        shutil.copy(folder / name, target / name)


@pytest.mark.parametrize(
    ("record_name", "names", "kwargs"),
    [
        ("100", ["100.hea", "100.dat"], {"sampfrom": 1000, "sampto": 5000}),
        (
            "flacformats",
            ["flacformats.hea", "flacformats.d0", "flacformats.d1", "flacformats.d2"],
            {},
        ),
        (
            "041s",
            ["041s.hea", "041s01.hea", "041s01.dat", "041s02.hea", "041s02.dat"],
            {"sampto": 1000},
        ),
    ],
    ids=["format-212", "flac", "multi-segment"],
)
def test_rdrecord_reads_cached_files_without_requests(
    physionet_cache, offline, record_name, names, kwargs
):
    """Files already in the physionet cache are read without any requests.

    That is only so with stream=True: otherwise the physionet package first gets
    the project's checksum list, which is not cached here.
    """
    folder = (
        SAMPLE_DATA / "multi-segment" / "041s" if record_name == "041s" else SAMPLE_DATA
    )
    cache_sample_files(physionet_cache, "demo", names, folder)

    record = wfdb.rdrecord(f"physionet://demo/1.0/{record_name}", **kwargs)

    expected = wfdb.rdrecord(str(folder / record_name), **kwargs)
    assert record.sig_name == expected.sig_name
    np.testing.assert_array_equal(record.p_signal, expected.p_signal)


def test_rdheader_and_rdann(physionet_cache, offline):
    cache_sample_files(physionet_cache, "demo", ["100.hea", "100.atr"])

    header = wfdb.rdheader("physionet://demo/1.0/100")
    annotation = wfdb.rdann("physionet://demo/1.0/100", "atr")

    assert header.sig_name == wfdb.rdheader("sample-data/100").sig_name
    expected = wfdb.rdann("sample-data/100", "atr")
    np.testing.assert_array_equal(annotation.sample, expected.sample)
    assert annotation.symbol == expected.symbol


def test_files_not_in_the_cache_are_requested(physionet_cache, offline):
    cache_sample_files(physionet_cache, "demo", ["100.hea"])
    # 100.dat is not cached, so it is requested from PhysioNet
    with pytest.raises(AssertionError, match="Unexpected request"):
        wfdb.rdrecord("physionet://demo/1.0/100")


@pytest.mark.network
def test_rdrecord_from_physionet(physionet_cache, capsys):
    """Read part of a record from PhysioNet, without downloading whole files."""
    record = wfdb.rdrecord("physionet://mitdb/1.0.0/100", sampfrom=1000, sampto=4600)
    annotation = wfdb.rdann("physionet://mitdb/1.0.0/100", "atr", sampto=4600)

    expected = wfdb.rdrecord("sample-data/100", sampfrom=1000, sampto=4600)
    np.testing.assert_array_equal(record.p_signal, expected.p_signal)
    np.testing.assert_array_equal(
        annotation.sample, wfdb.rdann("sample-data/100", "atr", sampto=4600).sample
    )
    # Nothing is downloaded into the cache, and no progress bars are shown
    assert not any(
        path.suffix in {".dat", ".hea"} for path in physionet_cache.rglob("*")
    )
    assert "%|" not in capsys.readouterr().err


@pytest.mark.parametrize(
    ("record_name", "names", "kwargs"),
    [
        ("100", ["100.hea", "100.dat"], {"sampfrom": 1000, "sampto": 5000}),
        # The signal length is worked out from the size of the signal file
        ("100-no-len", ["100-no-len.hea", "100.dat"], {}),
        (
            "flacformats",
            ["flacformats.hea", "flacformats.d0", "flacformats.d1", "flacformats.d2"],
            {},
        ),
        (
            "041s",
            ["041s.hea", "041s01.hea", "041s01.dat", "041s02.hea", "041s02.dat"],
            {"sampto": 1000},
        ),
    ],
    ids=["format-212", "no-length", "flac", "multi-segment"],
)
def test_pn_dir_reads_through_physionet(
    physionet_cache, offline, record_name, names, kwargs
):
    """pn_dir reads go through physionet://, so cached files need no requests."""
    folder = (
        SAMPLE_DATA / "multi-segment" / "041s" if record_name == "041s" else SAMPLE_DATA
    )
    cache_sample_files(physionet_cache, "demo", names, folder)

    with pytest.warns(FutureWarning, match="pn_dir is deprecated"):
        record = wfdb.rdrecord(record_name, pn_dir="demo/1.0", **kwargs)

    expected = wfdb.rdrecord(str(folder / record_name), **kwargs)
    assert record.sig_name == expected.sig_name
    np.testing.assert_array_equal(record.p_signal, expected.p_signal)


def test_sigavg_reads_annotations_from_pn_dir(
    physionet_cache, offline, tmp_path, monkeypatch
):
    from wfdb.processing import sigavg

    cache_sample_files(physionet_cache, "demo", ["100.hea", "100.dat", "100.atr"])
    expected = sigavg("sample-data/100", "atr", return_df=True)
    monkeypatch.chdir(tmp_path)

    with pytest.warns(FutureWarning, match="pn_dir is deprecated"):
        actual = sigavg("100", "atr", pn_dir="demo/1.0", return_df=True)
    assert actual.equals(expected)


def test_pn_dir_rdheader_and_rdann(physionet_cache, offline):
    cache_sample_files(physionet_cache, "demo", ["100.hea", "100.atr"])

    with pytest.warns(FutureWarning, match="pn_dir is deprecated") as caught:
        header = wfdb.rdheader("100", pn_dir="demo/1.0")
        annotation = wfdb.rdann("100", "atr", pn_dir="demo/1.0")
    assert len([w for w in caught if w.category is FutureWarning]) == 2

    assert header.sig_name == wfdb.rdheader("sample-data/100").sig_name
    expected = wfdb.rdann("sample-data/100", "atr")
    np.testing.assert_array_equal(annotation.sample, expected.sample)


@pytest.mark.parametrize(
    ("reader", "kwargs"),
    [
        (wfdb.rdheader, {}),
        (wfdb.rdrecord, {"sampto": 4}),
        (wfdb.rdsamp, {"sampto": 4}),
    ],
)
def test_pn_dir_warns_once_with_explicit_uri(physionet_cache, offline, reader, kwargs):
    """Legacy readers give one copyable migration path per call."""
    cache_sample_files(physionet_cache, "demo", ["100.hea", "100.dat"])
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", FutureWarning)
        reader("100", pn_dir="demo/1.0", **kwargs)
    notices = [item for item in caught if item.category is FutureWarning]
    assert len(notices) == 1
    assert "physionet://demo/1.0/100" in str(notices[0].message)


@pytest.mark.parametrize(
    ("reader", "kwargs"),
    [(wfdb.rdann, {"extension": "atr"})],
)
def test_pn_dir_annotation_warning_names_file(physionet_cache, offline, reader, kwargs):
    cache_sample_files(physionet_cache, "demo", ["100.hea", "100.atr"])
    with pytest.warns(FutureWarning, match="physionet://demo/1.0/100.atr"):
        reader("100", pn_dir="demo/1.0", **kwargs)


def test_custom_index_pn_dir_warning_names_http_url(monkeypatch):
    """A custom server gets a copyable URL instead of a PhysioNet URI."""
    opened = []

    def openurl(url, mode="r", **kwargs):
        opened.append(url)
        return io.BytesIO((SAMPLE_DATA / "100.hea").read_bytes())

    monkeypatch.setattr(wfdb.io._url, "openurl", openurl)
    wfdb.io.download.set_db_index_url("https://mirror.example.org/files/")
    try:
        with pytest.warns(
            FutureWarning, match="https://mirror.example.org/files/demo/1.0/100"
        ):
            wfdb.rdheader("100", pn_dir="demo/1.0")
    finally:
        wfdb.io.download.set_db_index_url()
    assert opened == ["https://mirror.example.org/files/demo/1.0/100.hea"]


@pytest.mark.parametrize("pn_dir", ["demo/1.0", "demo/1.0/files", "demo"])
def test_pn_dir_record_name_with_folders(physionet_cache, offline, versions, pn_dir):
    """Folders at the start of the record name are folders in the database."""
    _, results = versions
    results["demo"] = "1.0"
    target = physionet_cache / "physionet.org" / "demo" / "1.0" / "files" / "p1"
    target.mkdir(parents=True)
    for name in ["100.hea", "100.dat", "100.atr"]:
        shutil.copy(SAMPLE_DATA / name, target / name)
    record_name = "p1/100" if pn_dir.endswith("files") else "files/p1/100"

    with pytest.warns(FutureWarning, match="pn_dir is deprecated") as caught:
        header = wfdb.rdheader(record_name, pn_dir=pn_dir)
        record = wfdb.rdrecord(record_name, pn_dir=pn_dir, sampto=1000)
        annotation = wfdb.rdann(record_name, "atr", pn_dir=pn_dir, sampto=1000)
    assert len([w for w in caught if w.category is FutureWarning]) == 3

    assert header.sig_name == ["MLII", "V5"]
    expected = wfdb.rdrecord("sample-data/100", sampto=1000)
    np.testing.assert_array_equal(record.p_signal, expected.p_signal)
    expected_ann = wfdb.rdann("sample-data/100", "atr", sampto=1000)
    np.testing.assert_array_equal(annotation.sample, expected_ann.sample)
    assert annotation.record_name == "100"


def test_pn_dir_multi_segment_record_in_a_folder(physionet_cache, offline):
    folder = SAMPLE_DATA / "multi-segment" / "041s"
    target = physionet_cache / "physionet.org" / "demo" / "1.0" / "subjects" / "041"
    target.mkdir(parents=True)
    for name in ["041s.hea", "041s01.hea", "041s01.dat", "041s02.hea", "041s02.dat"]:
        shutil.copy(folder / name, target / name)

    with pytest.warns(FutureWarning, match="pn_dir is deprecated"):
        record = wfdb.rdrecord("subjects/041/041s", pn_dir="demo/1.0", sampto=1000)

    expected = wfdb.rdrecord(str(folder / "041s"), sampto=1000)
    np.testing.assert_array_equal(record.p_signal, expected.p_signal)


@pytest.mark.network
def test_pn_dir_record_name_with_folders_from_physionet():
    header = wfdb.rdheader(
        "files/p1000/p10000032/s40689238/40689238", pn_dir="mimic-iv-ecg/1.0"
    )
    assert header.sig_len == 5000


@pytest.fixture
def versions(monkeypatch):
    """Replace physionet.latest_version, recording calls, and clear the cache."""
    import physionet

    calls = []
    results = {}

    def latest_version(db_dir):
        calls.append(db_dir)
        result = results.get(db_dir, "1.0.0")
        if isinstance(result, list):
            result = result.pop(0)
        if isinstance(result, Exception):
            raise result
        return result

    monkeypatch.setattr(physionet, "latest_version", latest_version)
    monkeypatch.setattr(wfdb.io.download.time, "sleep", lambda seconds: None)
    wfdb.io.download._latest_version.cache_clear()
    yield calls, results
    wfdb.io.download._latest_version.cache_clear()


def api_error(status):
    from physionet.api.exceptions import PhysioNetAPIError

    response = requests.Response()
    response.status_code = status
    return PhysioNetAPIError(f"HTTP {status}", response=response)


def test_get_version_is_looked_up_once_per_database(versions):
    calls, _ = versions
    assert wfdb.io.download.get_version("mitdb") == "1.0.0"
    assert wfdb.io.download.get_version("mitdb/x") == "1.0.0"
    assert wfdb.io.download.get_version("afdb") == "1.0.0"
    assert calls == ["mitdb", "afdb"]


def test_get_version_retries_while_physionet_is_unavailable(versions):
    calls, results = versions
    results["mitdb"] = [api_error(502), ConnectionError("unreachable"), "1.0.0"]
    assert wfdb.io.download.get_version("mitdb") == "1.0.0"
    assert calls == ["mitdb"] * 3


def test_get_version_errors(versions):
    from physionet.api.exceptions import NotFoundError, PhysioNetAPIError

    calls, results = versions
    results["nosuchdb"] = NotFoundError("Not found")
    with pytest.raises(FileNotFoundError, match="no database 'nosuchdb'"):
        wfdb.io.download.get_version("nosuchdb")

    # Other errors are not retried, and server errors only so many times
    results["private"] = api_error(403)
    with pytest.raises(PhysioNetAPIError):
        wfdb.io.download.get_version("private")
    results["down"] = [api_error(503)] * 5
    with pytest.raises(PhysioNetAPIError):
        wfdb.io.download.get_version("down")
    assert calls.count("private") == 1
    assert calls.count("down") == wfdb.io.download.VERSION_ATTEMPTS


def test_other_servers_are_read_without_physionet(monkeypatch):
    """With set_db_index_url, pn_dir files are read from that server, as before."""
    opened = []

    def openurl(url, mode="r", **kwargs):
        opened.append(url)
        return io.BytesIO(b"100 1 360 10\n")

    monkeypatch.setattr(wfdb.io._url, "openurl", openurl)
    wfdb.io.download.set_db_index_url("https://mirror.example.org/files/")
    try:
        assert wfdb.io.download._physionet_uri("mitdb/1.0.0", "100.hea") is None
        assert wfdb.io.download._stream_header("100.hea", "mitdb/1.0.0").startswith(
            "100"
        )
    finally:
        wfdb.io.download.set_db_index_url()
    assert opened == ["https://mirror.example.org/files/mitdb/1.0.0/100.hea"]
    assert (
        wfdb.io.download._physionet_uri("mitdb/1.0.0", "100.hea")
        == "physionet://mitdb/1.0.0/100.hea"
    )


@pytest.fixture
def demo_database(physionet_cache, offline, versions, monkeypatch):
    """A database 'demo', version 1.0, in the physionet cache, with downloads recorded.

    Returns the list of keyword arguments that physionet.download was called with.
    """
    import physionet

    _, results = versions
    results["demo"] = "1.0"
    project = physionet_cache / "physionet.org" / "demo" / "1.0"
    (project / "sub").mkdir(parents=True)
    (project / "RECORDS").write_text("100\n041s\n")
    (project / "ANNOTATORS").write_text("atr\tReference beat annotations\n")
    (project / "sub" / "RECORDS").write_text("200\n")
    (project / "sub" / "200.hea").write_text(
        "200 1 360 10\n200.dat 16 200 16 0 0 0 0 ECG\n"
    )
    shutil.copy(SAMPLE_DATA / "100.hea", project)
    for path in (SAMPLE_DATA / "multi-segment" / "041s").glob("*.hea"):
        shutil.copy(path, project)

    # The checksum list: 100 has annotations, 041s does not
    manifest = physionet_cache / "physionet.org" / ".manifests" / "demo" / "1.0"
    manifest.mkdir(parents=True)
    names = ["RECORDS", "ANNOTATORS", "100.hea", "100.dat", "100.atr", "041s.hea"]
    names += ["041s01.hea", "041s01.dat", "041s02.hea", "041s02.dat"]
    names += ["sub/RECORDS", "sub/200.hea", "sub/200.dat", "sub/200.atr"]
    (manifest / "SHA256SUMS.txt").write_text(
        "".join(f"{'0' * 64}  {n}\n" for n in names)
    )
    (manifest / "ACCESS").write_text("open\n")

    calls = []
    monkeypatch.setattr(physionet, "download", lambda *a, **kw: calls.append((a, kw)))
    # dl_database checks that the database's web page exists
    monkeypatch.setattr(wfdb.io._url, "openurl", lambda url, *a, **kw: io.BytesIO())
    return calls


def test_dl_database_downloads_with_physionet(demo_database, tmp_path):
    wfdb.dl_database("demo", str(tmp_path / "out"), annotators=["atr"])

    [(args, kwargs)] = demo_database
    assert args == ("demo", "1.0")
    files = kwargs.pop("files")
    assert kwargs == {
        "output_dir": str(tmp_path / "out"),
        "verbose": False,
        "show_progress": False,
        "jobs": 2,
        "overwrite": False,
    }
    # Each record's header and signal files, and the annotation files there are
    expected = ["100.hea", "100.dat", "100.atr", "041s.hea", "041s01.hea"]
    expected += ["041s01.dat", "041s02.hea", "041s02.dat"]
    assert files == {name: name for name in expected}


@pytest.mark.parametrize("records", ["100", ("100",)])
def test_download_records_selects_wfdb_files(demo_database, tmp_path, capsys, records):
    """The readable name keeps WFDB record selection and PhysioNet transfer."""
    out = tmp_path / "out"

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", FutureWarning)
        saved = wfdb.download_records(
            "demo", out, version="1.0", records=records, annotators="atr"
        )
    assert not [item for item in caught if item.category is FutureWarning]

    [(args, kwargs)] = demo_database
    assert args == ("demo", "1.0")
    assert kwargs["output_dir"] == str(out)
    assert kwargs["files"] == {
        "100.hea": "100.hea",
        "100.dat": "100.dat",
        "100.atr": "100.atr",
    }
    assert saved == [out / "100.hea", out / "100.dat", out / "100.atr"]
    assert capsys.readouterr().out == ""


def test_list_records_reads_records_file(demo_database):
    """The readable name returns records from the selected RECORDS file."""
    assert wfdb.list_records("demo") == ["100", "041s"]
    assert wfdb.io.list_records("demo/sub", version="1.0") == ["200"]


@pytest.mark.parametrize("version", [None, "1.0"])
def test_download_and_list_records_share_database_path(
    demo_database, tmp_path, version
):
    """A versioned subfolder identifies the same records in both functions."""
    database = "demo/sub"
    assert wfdb.list_records(database, version=version) == ["200"]

    saved = wfdb.download_records(
        database, tmp_path / "out", version=version, records="200", annotators=[]
    )

    [(args, kwargs)] = demo_database
    assert args == ("demo", "1.0")
    assert kwargs["files"] == {
        "sub/200.hea": "200.hea",
        "sub/200.dat": "200.dat",
    }
    assert saved == [tmp_path / "out/200.hea", tmp_path / "out/200.dat"]


def test_download_records_all_sentinels_and_annotation_selection(
    demo_database, tmp_path
):
    """Callers can explicitly select all records and annotations."""
    wfdb.download_records("demo", tmp_path / "out", records="all", annotators="all")

    [(args, kwargs)] = demo_database
    assert args == ("demo", "1.0")
    assert "100.hea" in kwargs["files"]
    assert "041s.hea" in kwargs["files"]
    assert "100.atr" in kwargs["files"]


def test_download_records_defaults_to_no_annotations(demo_database, tmp_path):
    """The new record downloader does not fetch annotations unless requested."""
    wfdb.download_records("demo", tmp_path / "out", records="100")

    [(_, kwargs)] = demo_database
    assert kwargs["files"] == {"100.hea": "100.hea", "100.dat": "100.dat"}


def test_list_and_download_records_expand_nested_folders(
    demo_database, physionet_cache, tmp_path
):
    """Nested RECORDS folders become concrete record paths in both APIs."""
    project = physionet_cache / "physionet.org" / "demo" / "1.0"
    (project / "sub" / "RECORDS").write_text("200\ndeep/\n")
    (project / "sub" / "deep").mkdir()
    (project / "sub" / "deep" / "RECORDS").write_text("300\n")
    (project / "sub" / "deep" / "300.hea").write_text(
        "300 1 360 10\n300.dat 16 200 16 0 0 0 0 ECG\n"
    )

    assert wfdb.list_records("demo/sub", version="1.0") == ["200", "deep/300"]
    saved = wfdb.download_records("demo/sub", tmp_path / "out", version="1.0")

    [(_, kwargs)] = demo_database
    assert kwargs["files"] == {
        "sub/200.hea": "200.hea",
        "sub/200.dat": "200.dat",
        "sub/deep/300.hea": "deep/300.hea",
        "sub/deep/300.dat": "deep/300.dat",
    }
    assert saved == [
        tmp_path / "out/200.hea",
        tmp_path / "out/200.dat",
        tmp_path / "out/deep/300.hea",
        tmp_path / "out/deep/300.dat",
    ]

    folder_saved = wfdb.download_records(
        "demo", tmp_path / "folder", version="1.0", records=["sub/"]
    )
    assert demo_database[1][1]["files"] == {
        "sub/200.hea": "sub/200.hea",
        "sub/200.dat": "sub/200.dat",
        "sub/deep/300.hea": "sub/deep/300.hea",
        "sub/deep/300.dat": "sub/deep/300.dat",
    }
    assert folder_saved == [
        tmp_path / "folder/sub/200.hea",
        tmp_path / "folder/sub/200.dat",
        tmp_path / "folder/sub/deep/300.hea",
        tmp_path / "folder/sub/deep/300.dat",
    ]

    flat_saved = wfdb.download_records(
        "demo",
        tmp_path / "flat",
        version="1.0",
        records=["sub/"],
        keep_subdirs=False,
    )
    assert flat_saved == [
        tmp_path / "flat/200.hea",
        tmp_path / "flat/200.dat",
        tmp_path / "flat/300.hea",
        tmp_path / "flat/300.dat",
    ]


def test_list_records_reads_sibling_folders_in_order(demo_database, physionet_cache):
    """Concurrent folder reads preserve the order of the parent listing."""
    project = physionet_cache / "physionet.org" / "demo" / "1.0"
    (project / "RECORDS").write_text("".join(f"part{i}/\n" for i in range(8)))
    for index in range(8):
        folder = project / f"part{index}"
        folder.mkdir()
        (folder / "RECORDS").write_text(f"record{index}\n")

    assert wfdb.list_records("demo", version="1.0") == [
        f"part{i}/record{i}" for i in range(8)
    ]


def test_download_records_rejects_invalid_record_selection(demo_database, tmp_path):
    """A malformed selection cannot be interpreted as record names."""
    with pytest.raises(TypeError, match="records must be"):
        wfdb.download_records("demo", tmp_path / "out", records=123)
    with pytest.raises(TypeError, match="records must be"):
        wfdb.download_records("demo", tmp_path / "out", records=None)
    with pytest.raises(TypeError, match="annotators must be"):
        wfdb.download_records("demo", tmp_path / "out", records="100", annotators=123)
    with pytest.raises(TypeError, match="annotators must be"):
        wfdb.download_records("demo", tmp_path / "out", records=[], annotators=123)
    assert demo_database == []


def test_download_records_empty_selection_is_noop(demo_database, tmp_path):
    """An empty record selection does not create a directory or download."""
    destination = tmp_path / "out"

    assert wfdb.download_records("demo", destination, records=[]) == []

    assert not destination.exists()
    assert demo_database == []


def test_dl_database_subdirectory_and_flat_layout(demo_database, tmp_path):
    out = tmp_path / "out"
    wfdb.dl_database("demo/sub", str(out), annotators=None)
    wfdb.dl_database(
        "demo", str(out), records=["100"], annotators=None, keep_subdirs=False
    )

    # Files are saved relative to the subdirectory, as before
    assert demo_database[0][1]["files"] == {
        "sub/200.hea": "200.hea",
        "sub/200.dat": "200.dat",
    }
    assert demo_database[1][1]["files"] == {"100.hea": "100.hea", "100.dat": "100.dat"}


@pytest.mark.parametrize("overwrite", [False, True])
def test_dl_database_overwrite(demo_database, tmp_path, overwrite):
    out = tmp_path / "out"
    out.mkdir()
    (out / "100.dat").write_bytes(b"saved before")
    wfdb.dl_database(
        "demo", str(out), records=["100"], annotators=None, overwrite=overwrite
    )

    # physionet replaces saved files itself, after checking every file and
    # destination, so wfdb removes nothing
    assert demo_database[0][1]["overwrite"] is overwrite
    assert (out / "100.dat").read_bytes() == b"saved before"


@pytest.mark.parametrize("keep_subdirs", [True, False])
def test_dl_files_downloads_with_physionet(demo_database, tmp_path, keep_subdirs):
    out = tmp_path / "out"
    wfdb.dl_files(
        "demo", str(out), ["100.hea", "sub/200.hea"], keep_subdirs=keep_subdirs
    )

    [(args, kwargs)] = demo_database
    assert args == ("demo", "1.0")
    expected = "sub/200.hea" if keep_subdirs else "200.hea"
    assert kwargs["files"] == {"100.hea": "100.hea", "sub/200.hea": expected}
    assert out.is_dir()


def test_dl_files_from_another_server(demo_database, monkeypatch, tmp_path):
    """With set_db_index_url, files are downloaded from that server, as before."""
    downloaded = []
    monkeypatch.setattr(wfdb.io.download, "dl_pn_file", downloaded.append)
    wfdb.io.download.set_db_index_url("https://mirror.example.org/files/")
    try:
        wfdb.dl_files("demo", str(tmp_path / "out"), ["100.hea"])
    finally:
        wfdb.io.download.set_db_index_url()
    assert demo_database == []
    assert [(name, subdir, db) for name, subdir, db, *_ in downloaded] == [
        ("100.hea", "", "demo/1.0")
    ]


@pytest.mark.parametrize(
    ("files", "keep_subdirs", "saved"),
    [
        # A path outside dl_dir
        (["../victim.dat"], True, "../victim.dat"),
        # Two files with one name, without their subdirectories
        (["RECORDS", "sub/RECORDS"], False, "RECORDS"),
        # Names that differ only in case, which are one file on macOS and Windows
        (["100.hea", "sub/100.HEA"], False, "100.hea"),
    ],
    ids=["outside", "same-name", "case"],
)
def test_dl_files_overwrite_replaces_nothing_for_an_unsafe_request(
    demo_database, monkeypatch, tmp_path, files, keep_subdirs, saved
):
    """physionet refuses these requests before replacing or downloading anything."""
    import physionet

    # The real physionet.download, which checks the request before any request
    monkeypatch.setattr(
        physionet, "download", importlib.import_module("physionet.download").download
    )
    out = tmp_path / "out"
    out.mkdir()
    (out / saved).write_bytes(b"saved before")

    with pytest.raises(ValueError):
        wfdb.dl_files(
            "demo", str(out), files, keep_subdirs=keep_subdirs, overwrite=True
        )
    assert (out / saved).read_bytes() == b"saved before"


def test_dl_files_overwrite_removes_nothing_itself(demo_database, tmp_path):
    """wfdb leaves replacing saved files to physionet, which checks them first."""
    out = tmp_path / "out"
    out.mkdir()
    (out / "100.hea").write_bytes(b"saved before")

    wfdb.dl_files("demo", str(out), ["100.hea", "999.hea"], overwrite=True)

    assert (out / "100.hea").read_bytes() == b"saved before"
    [(args, kwargs)] = demo_database
    assert kwargs["overwrite"] is True
    assert kwargs["files"] == {"100.hea": "100.hea", "999.hea": "999.hea"}


@pytest.fixture
def published_databases(monkeypatch):
    """Databases returned by physionet.list_projects, with the calls recorded."""
    import physionet

    def project(slug, version, title):
        return physionet.api.PublishedProject.from_dict(
            {
                "slug": slug,
                "version": version,
                "title": title,
                "resource_type": "Database",
                "is_latest_version": True,
            }
        )

    projects = [
        project("ludb", "1.0.1", "Lobachevsky University Database"),
        project("mitdb", "1.0.0", "MIT-BIH Arrhythmia Database"),
    ]
    calls = []

    def list_projects(*args, **kwargs):
        calls.append((args, kwargs))
        return projects

    monkeypatch.setattr(physionet, "list_projects", list_projects)
    return projects, calls


@pytest.mark.parametrize("all_versions", [False, True])
def test_list_databases_uses_physionet_list_projects(published_databases, all_versions):
    """list_databases returns the physionet package's database projects."""
    projects, calls = published_databases

    assert wfdb.list_databases(all_versions=all_versions) is projects
    assert wfdb.io.list_databases is wfdb.list_databases
    assert calls == [(("database",), {"all_versions": all_versions})]


def test_get_dbs_keeps_slug_and_title_pairs(published_databases):
    """get_dbs keeps its legacy return value, built from the latest databases."""
    _, calls = published_databases

    assert wfdb.get_dbs() == [
        ["ludb", "Lobachevsky University Database"],
        ["mitdb", "MIT-BIH Arrhythmia Database"],
    ]
    assert calls == [(("database",), {"all_versions": False})]


def test_list_databases_passes_on_connection_errors(monkeypatch):
    import physionet

    def list_projects(*args, **kwargs):
        raise ConnectionError("PhysioNet is unavailable")

    monkeypatch.setattr(physionet, "list_projects", list_projects)
    with pytest.raises(ConnectionError):
        wfdb.list_databases()
    with pytest.raises(ConnectionError):
        wfdb.get_dbs()


@pytest.mark.network
def test_list_databases_from_physionet():
    databases = wfdb.list_databases()
    mitdb = next(db for db in databases if db.slug == "mitdb")
    assert mitdb.title == "MIT-BIH Arrhythmia Database"
    assert mitdb.version
    assert len({db.slug for db in databases}) == len(databases)


@pytest.mark.network
def test_get_dbs_from_physionet():
    dbs = wfdb.get_dbs()
    assert ["mitdb", "MIT-BIH Arrhythmia Database"] in dbs
    assert len({slug for slug, title in dbs}) == len(dbs)


@pytest.mark.parametrize("protocol", ["physionet", "memory"])
def test_converters_read_uris(
    physionet_cache, offline, tmp_path, monkeypatch, protocol
):
    """read_edf, read_wav and rdedfann read URIs, without saving a copy."""
    from wfdb.io.convert.edf import rdedfann, read_edf
    from wfdb.io.convert.wav import read_wav

    names = ["n16.edf", "SC4001E0-PSG.wav", "test_edfann.edf"]
    if protocol == "physionet":
        cache_sample_files(physionet_cache, "demo", names)
        base = "physionet://demo/1.0"
    else:
        memory = fsspec.filesystem("memory")
        for name in names:
            memory.pipe(f"/converters/{name}", (SAMPLE_DATA / name).read_bytes())
        base = "memory://converters"
    workdir = tmp_path / "workdir"
    workdir.mkdir()
    monkeypatch.chdir(workdir)
    local = Path(__file__).parent.parent / SAMPLE_DATA

    edf = read_edf(f"{base}/n16.edf")
    wav = read_wav(f"{base}/SC4001E0-PSG.wav")
    ann = rdedfann(f"{base}/test_edfann.edf")

    expected = read_edf(str(local / "n16.edf"))
    assert edf.record_name == expected.record_name == "n16"
    np.testing.assert_array_equal(edf.p_signal, expected.p_signal)
    expected = read_wav(str(local / "SC4001E0-PSG.wav"))
    assert wav.record_name == expected.record_name
    np.testing.assert_array_equal(wav.d_signal, expected.d_signal)
    assert ann == rdedfann(str(local / "test_edfann.edf"))
    assert list(workdir.iterdir()) == []
    if protocol == "memory":
        fsspec.filesystem("memory").rm("/converters", recursive=True)


def test_record_converters_read_physionet_uris(
    physionet_cache, offline, tmp_path, monkeypatch
):
    """Functions that read a record with rdrecord also take physionet:// URIs."""
    from wfdb.io.convert.matlab import wfdb_to_mat
    from wfdb.processing import sigavg

    cache_sample_files(physionet_cache, "demo", ["100.hea", "100.dat", "100.atr"])
    local = Path(__file__).parent.parent / SAMPLE_DATA / "100"
    workdir = tmp_path / "workdir"
    workdir.mkdir()
    monkeypatch.chdir(workdir)

    wfdb_to_mat("physionet://demo/1.0/100", sampto=1000)
    averaged = sigavg("physionet://demo/1.0/100", "atr", stop_range=1, return_df=True)

    assert sorted(p.name for p in workdir.iterdir()) == ["100m.hea", "100m.mat"]
    expected = sigavg(str(local), "atr", stop_range=1, return_df=True)
    assert averaged.equals(expected)


class CountingFile:
    """A file that counts the bytes read from it."""

    def __init__(self, f, counts):
        self._f = f
        self._counts = counts

    def read(self, *args):
        data = self._f.read(*args)
        self._counts.append(len(data))
        return data

    def __getattr__(self, name):
        return getattr(self._f, name)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self._f.close()


@pytest.mark.parametrize("protocol", ["physionet", "memory"])
def test_read_edf_header_only_reads_only_the_header(
    physionet_cache, offline, monkeypatch, protocol
):
    """A URI is read as needed, so header_only does not fetch the signals."""
    from wfdb.io.convert.edf import read_edf

    if protocol == "physionet":
        cache_sample_files(physionet_cache, "demo", ["n16.edf"])
        uri = "physionet://demo/1.0/n16.edf"
    else:
        fsspec.filesystem("memory").pipe(
            "/header-only/n16.edf", (SAMPLE_DATA / "n16.edf").read_bytes()
        )
        uri = "memory://header-only/n16.edf"
    filesystem = type(fsspec.filesystem(protocol))
    real_open = filesystem._open
    counts = []
    monkeypatch.setattr(
        filesystem,
        "_open",
        lambda self, *args, **kwargs: CountingFile(
            real_open(self, *args, **kwargs), counts
        ),
    )

    header = read_edf(uri, header_only=True)

    assert sum(counts) == 256 * (header["n_sig"] + 1)
    assert sum(counts) < (SAMPLE_DATA / "n16.edf").stat().st_size
    if protocol == "memory":
        fsspec.filesystem("memory").rm("/header-only", recursive=True)
