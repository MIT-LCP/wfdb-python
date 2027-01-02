import gzip
import http.server
import threading
import time
from pathlib import Path

import fsspec
import numpy as np
import pytest
import requests

import wfdb
import wfdb.io._url
from tests._legacy_reader import read_mutable_record


class TestNetFiles:
    """Test accessing remote files."""

    def test_timeout(self, monkeypatch):
        """Test that a server that does not respond causes a timeout error.

        Without a timeout, the request would wait for the server forever.
        """
        monkeypatch.setattr(wfdb.io._url, "TIMEOUT", (5, 0.2))
        with DummyHTTPServer({"/foo.txt": b"foo"}, delay=1.5) as server:
            with pytest.raises(requests.exceptions.Timeout):
                with wfdb.io._url.openurl(server.url("/foo.txt"), "rb") as f:
                    f.read()

    def test_requests(self):
        """Test reading a remote file using various APIs.

        This tests that we can create a file object using
        wfdb.io._url.openurl(), and tests that the object implements
        the standard Python API functions for a file of the
        appropriate type.

        Parameters
        ----------
        N/A

        Returns
        -------
        N/A

        """

        text_data = """
        BERNARDO: Who's there?
        FRANCISCO: Nay, answer me: stand, and unfold yourself.
        BERNARDO: Long live the king!
        FRANCISCO: Bernardo?
        BERNARDO: He.
        FRANCISCO: You come most carefully upon your hour.
        BERNARDO: 'Tis now struck twelve; get thee to bed, Francisco.
        """
        binary_data = text_data.encode()
        file_content = {"/foo.txt": binary_data}

        # Test all possible combinations of:
        #  - whether or not the server supports compression
        #  - whether or not the server supports random access
        #  - chosen buffering policy
        for allow_gzip in (False, True):
            for allow_range in (False, True):
                with DummyHTTPServer(
                    file_content=file_content,
                    allow_gzip=allow_gzip,
                    allow_range=allow_range,
                ) as server:
                    url = server.url("/foo.txt")
                    for buffering in (-2, -1, 0, 20):
                        self._test_text(url, text_data, buffering)
                        self._test_binary(url, binary_data, buffering)

    def _test_text(self, url, content, buffering):
        """Test reading a URL using text-mode file APIs.

        Parameters
        ----------
        url : str
            URL of the remote resource.
        content : str
            Expected content of the resource.
        buffering : int
            Buffering policy for openurl().

        Returns
        -------
        N/A

        """
        # read(-1), readable(), seekable()
        with wfdb.io._url.openurl(url, "r", buffering=buffering) as tf:
            assert tf.readable()
            assert tf.seekable()
            assert tf.read() == content
            assert tf.read() == ""

        # read(10)
        with wfdb.io._url.openurl(url, "r", buffering=buffering) as tf:
            result = ""
            while True:
                chunk = tf.read(10)
                result += chunk
                if len(chunk) < 10:
                    break
            assert result == content

        # readline(), seek(), tell()
        with wfdb.io._url.openurl(url, "r", buffering=buffering) as tf:
            result = ""
            while True:
                rpos = tf.tell()
                tf.seek(0)
                tf.seek(rpos)
                chunk = tf.readline()
                result += chunk
                if len(chunk) == 0:
                    break
            assert result == content

    def _test_binary(self, url, content, buffering):
        """Test reading a URL using binary-mode file APIs.

        Parameters
        ----------
        url : str
            URL of the remote resource.
        content : bytes
            Expected content of the resource.
        buffering : int
            Buffering policy for openurl().

        Returns
        -------
        N/A

        """
        # read(-1), readable(), seekable()
        with wfdb.io._url.openurl(url, "rb", buffering=buffering) as bf:
            assert bf.readable()
            assert bf.seekable()
            assert bf.read() == content
            assert bf.read() == b""
            assert bf.tell() == len(content)

        # read(10)
        with wfdb.io._url.openurl(url, "rb", buffering=buffering) as bf:
            result = b""
            while True:
                chunk = bf.read(10)
                result += chunk
                if len(chunk) < 10:
                    break
            assert result == content
            assert bf.tell() == len(content)

        # readline()
        with wfdb.io._url.openurl(url, "rb", buffering=buffering) as bf:
            result = b""
            while True:
                chunk = bf.readline()
                result += chunk
                if len(chunk) == 0:
                    break
            assert result == content
            assert bf.tell() == len(content)

        # read1(10), seek(), tell()
        with wfdb.io._url.openurl(url, "rb", buffering=buffering) as bf:
            bf.seek(0, 2)
            assert bf.tell() == len(content)
            bf.seek(0)
            result = b""
            while True:
                rpos = bf.tell()
                bf.seek(0)
                bf.seek(rpos)
                chunk = bf.read1(10)
                result += chunk
                if len(chunk) == 0:
                    break
            assert result == content
            assert bf.tell() == len(content)

        # readinto(bytearray(10))
        with wfdb.io._url.openurl(url, "rb", buffering=buffering) as bf:
            result = b""
            chunk = bytearray(10)
            while True:
                count = bf.readinto(chunk)
                result += chunk[:count]
                if count < 10:
                    break
            assert result == content
            assert bf.tell() == len(content)

        # readinto1(bytearray(10))
        with wfdb.io._url.openurl(url, "rb", buffering=buffering) as bf:
            result = b""
            chunk = bytearray(10)
            while True:
                count = bf.readinto1(chunk)
                result += chunk[:count]
                if count == 0:
                    break
            assert result == content
            assert bf.tell() == len(content)

        # seek() before the first read
        for start in (5, len(content) - 5, len(content) + 5):
            with wfdb.io._url.openurl(url, "rb", buffering=buffering) as bf:
                bf.seek(start)
                assert bf.read(3) == content[start : start + 3]
                assert bf.read() == content[start + 3 :]

    def test_sequential_reads(self):
        """Reading a file in small pieces doesn't take one request per piece."""
        content = bytes(range(256)) * 8192
        with DummyHTTPServer({"/foo.dat": content}, allow_gzip=False) as server:
            with wfdb.io._url.openurl(server.url("/foo.dat"), "rb") as f:
                pieces = iter(lambda: f.read(8192), b"")
                assert b"".join(pieces) == content
            # 2 MB in 8 KB pieces: 32 KB, 64 KB, ..., 1 MB, then the rest
            assert len(server.ranges) <= 8

    def test_readahead_reset(self):
        """A read elsewhere in the file starts again with a small request."""
        content = bytes(range(256)) * 8192
        with DummyHTTPServer({"/foo.dat": content}, allow_gzip=False) as server:
            with wfdb.io._url.openurl(server.url("/foo.dat"), "rb") as f:
                for _ in range(100):
                    f.read(8192)
                f.seek(1500000)
                assert f.read(100) == content[1500000:1500100]
            assert server.ranges[-1] == "bytes=1500000-1532767"


class TestRemoteFLACFiles:
    """Test reading FLAC files over HTTP."""

    def test_whole_file(self):
        """Test reading a complete FLAC file using local and HTTP APIs.

        This tests that we can read the file 'sample-data/flacformats.d2'
        (a 24-bit FLAC stream) using the soundfile library, first by
        reading the file from the local filesystem, and then using
        wfdb.io._url.openurl() to access it through a simulated web server.

        This is meant to verify that the soundfile library works using only
        the standard Python file object API (as implemented by
        wfdb.io._url.NetFile), and doesn't require the input file to be an
        actual io.FileIO object.

        Parameters
        ----------
        N/A

        Returns
        -------
        N/A

        """
        import numpy as np
        import soundfile

        data_file_path = "sample-data/flacformats.d2"
        expected_format = "FLAC"
        expected_subtype = "PCM_24"

        # Read the file using standard file I/O
        sf1 = soundfile.SoundFile(data_file_path)
        assert sf1.format == expected_format
        assert sf1.subtype == expected_subtype
        data1 = sf1.read()

        # Read the file using HTTP
        with open(data_file_path, "rb") as f:
            file_content = {"/foo.dat": f.read()}
        with DummyHTTPServer(file_content) as server:
            url = server.url("/foo.dat")
            file2 = wfdb.io._url.openurl(url, "rb")
            sf2 = soundfile.SoundFile(file2)
            assert sf2.format == expected_format
            assert sf2.subtype == expected_subtype
            data2 = sf2.read()

        # Check that results are equal
        np.testing.assert_array_equal(data1, data2)


class DummyHTTPServer(http.server.HTTPServer):
    """HTTPServer used to simulate a web server for testing.

    The server may be used as a context manager (using "with"); during
    execution of the "with" block, a background thread runs that
    listens for and handles client requests.

    Attributes
    ----------
    file_content : dict
        Dictionary containing the content of each file on the server.
        The keys are absolute paths (such as "/foo.txt"); the values
        are the corresponding content (bytes).
    allow_gzip : bool, optional
        True if the server should return compressed responses (using
        "Content-Encoding: gzip") when the client requests them (using
        "Accept-Encoding: gzip").
    allow_range : bool, optional
        True if the server should return partial responses (using 206
        Partial Content and "Content-Range") when the client requests
        them (using "Range").
    delay : float, optional
        Number of seconds that the server waits before it responds to a
        request (to simulate a server that does not respond).
    ranges : list
        The Range header (or None) of each GET request the server received.
    bytes_served : int
        Number of response body bytes served to GET requests.
    server_address : tuple (str, int), optional
        A tuple specifying the address and port number where the
        server should listen for connections.  If the port is 0, an
        arbitrary unused port is selected.  The default address is
        "127.0.0.1" and the default port is 0.

    """

    def __init__(
        self,
        file_content,
        allow_gzip=True,
        allow_range=True,
        delay=0,
        server_address=("127.0.0.1", 0),
    ):
        super().__init__(server_address, DummyHTTPRequestHandler)
        self.file_content = file_content
        self.allow_gzip = allow_gzip
        self.allow_range = allow_range
        self.delay = delay
        self.ranges = []
        self.bytes_served = 0

    def url(self, path="/"):
        """Generate a URL that points to a file on this server.

        Parameters
        ----------
        path : str, optional
            Path of the file on the server.

        Returns
        -------
        url : str
            Absolute URL for the specified file.

        """
        return "http://127.0.0.1:%d/%s" % (
            self.server_address[1],
            path.lstrip("/"),
        )

    def __enter__(self):
        super().__enter__()
        self.thread = threading.Thread(target=self.serve_forever)
        self.thread.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.shutdown()
        self.thread.join()
        self.thread = None
        return super().__exit__(exc_type, exc_val, exc_tb)


class DummyHTTPRequestHandler(http.server.BaseHTTPRequestHandler):
    """HTTPRequestHandler used to simulate a web server for testing."""

    def do_HEAD(self):
        self.send_head()

    def do_GET(self):
        body = self.send_head()
        self.wfile.write(body)

    def log_message(self, message, *args):
        pass

    def send_head(self):
        time.sleep(self.server.delay)
        content = self.server.file_content.get(self.path)
        if content is None:
            self.send_error(404)
            return b""

        headers = {"Content-Type": "text/plain"}
        status = 200
        if self.command == "GET":
            self.server.ranges.append(self.headers.get("Range"))

        if self.server.allow_gzip:
            headers["Vary"] = "Accept-Encoding"
            if "gzip" in self.headers.get("Accept-Encoding", ""):
                content = gzip.compress(content)
                headers["Content-Encoding"] = "gzip"

        if self.server.allow_range:
            headers["Accept-Ranges"] = "bytes"
            req_range = self.headers.get("Range", "")
            if req_range.startswith("bytes="):
                start, end = req_range.split("=")[1].split("-")
                start = int(start)
                if end == "":
                    end = len(content)
                else:
                    end = min(len(content), int(end) + 1)
                if start < end:
                    status = 206
                    resp_range = "bytes %d-%d/%d" % (
                        start,
                        end - 1,
                        len(content),
                    )
                    content = content[start:end]
                else:
                    status = 416
                    resp_range = "bytes */%d" % len(content)
                    content = b""
                headers["Content-Range"] = resp_range

        headers["Content-Length"] = len(content)
        if self.command == "GET":
            self.server.bytes_served += len(content)
        self.send_response(status)
        for h, v in sorted(headers.items()):
            self.send_header(h, v)
        self.end_headers()
        return content


def test_explicit_http_record_path_reads_files_from_one_server():
    """A record URL resolves its signal and annotation files on that server."""
    pytest.importorskip("aiohttp")
    files = {
        f"/db/{name}": (Path("sample-data") / name).read_bytes()
        for name in ("100.hea", "100.dat", "100.atr")
    }
    with DummyHTTPServer(files, allow_gzip=False) as server:
        stem = server.url("db/100")
        record = read_mutable_record(stem, layout="uniform", stop=4, kind="digital")
        annotation = wfdb.read_annotations(stem + ".atr", stop=100)

    local = read_mutable_record(
        "sample-data/100", layout="uniform", stop=4, kind="digital"
    )
    np.testing.assert_array_equal(record.digital_signals, local.digital_signals)
    assert annotation.sample_indices.size > 0
    assert any(value is not None for value in server.ranges)


def test_explicit_http_record_path_uses_uncompressed_byte_ranges():
    """Gzip-capable servers still return ranges of the original signal file."""
    pytest.importorskip("aiohttp")
    files = {
        f"/db/{name}": (Path("sample-data") / name).read_bytes()
        for name in ("100-no-len.hea", "100.dat")
    }
    with DummyHTTPServer(files, allow_gzip=True) as server:
        record = read_mutable_record(
            server.url("db/100-no-len"),
            layout="uniform",
            start=649990,
            stop=650000,
            kind="digital",
        )

    expected = read_mutable_record(
        "sample-data/100-no-len",
        layout="uniform",
        start=649990,
        stop=650000,
        kind="digital",
    )
    np.testing.assert_array_equal(record.digital_signals, expected.digital_signals)
    assert any(value is not None for value in server.ranges)


@pytest.mark.parametrize("window", [{}, {"start": 100, "stop": 200}])
def test_explicit_http_record_path_reads_flac_files(window):
    """FLAC signal files are read from a URL like those of other formats."""
    pytest.importorskip("aiohttp")
    pytest.importorskip("soundfile")
    files = {
        f"/db/{path.name}": path.read_bytes()
        for path in Path("sample-data").glob("flacformats.*")
    }
    with DummyHTTPServer(files, allow_gzip=False) as server:
        record = wfdb.read_record(
            server.url("db/flacformats"), layout="uniform", kind="digital", **window
        )

    local = wfdb.read_record(
        "sample-data/flacformats", layout="uniform", kind="digital", **window
    )
    np.testing.assert_array_equal(record.signals.values, local.signals.values)


def test_explicit_http_record_path_names_a_file_that_is_not_flac():
    """The error for a bad FLAC file names its URL."""
    pytest.importorskip("aiohttp")
    pytest.importorskip("soundfile")
    files = {
        "/db/flacformats.hea": Path("sample-data/flacformats.hea").read_bytes(),
        **{f"/db/flacformats.d{i}": b"not FLAC" for i in range(3)},
    }
    with (
        DummyHTTPServer(files, allow_gzip=False) as server,
        pytest.raises(ValueError, match=r"http://.*flacformats\.d\d is not a FLAC"),
    ):
        wfdb.read_record(server.url("db/flacformats"), layout="uniform")


@pytest.fixture(scope="module")
def flac_record(tmp_path_factory):
    """Return the samples of a FLAC record of 5.8 MB, and its files on a server."""
    pytest.importorskip("aiohttp")
    pytest.importorskip("soundfile")
    folder = tmp_path_factory.mktemp("flac")
    samples = np.random.default_rng(0).integers(-3000, 3000, (1_800_000, 2))
    wfdb.write_signals(
        folder / "noise",
        samples,
        fs=250,
        kind="digital",
        formats="516",
        channel_names=["a", "b"],
        units=["mV", "mV"],
        adc_gain=[200, 200],
        baseline=[0, 0],
        missing="none",
    )
    files = {f"/db/{path.name}": path.read_bytes() for path in folder.iterdir()}
    return samples, files


@pytest.mark.parametrize("start", [0, 900_000, 1_797_500])
def test_flac_window_from_http_downloads_little_more_than_it_needs(flac_record, start):
    samples, files = flac_record
    with DummyHTTPServer(files, allow_gzip=False) as server:
        record = wfdb.read_record(
            server.url("db/noise"),
            layout="uniform",
            kind="digital",
            start=start,
            stop=start + 2500,
        )
    np.testing.assert_array_equal(record.signals.values, samples[start : start + 2500])
    assert server.bytes_served < 600_000


def test_flac_record_from_http_is_downloaded_once(flac_record):
    """The decoder's seeks backward do not download parts again."""
    samples, files = flac_record
    with DummyHTTPServer(files, allow_gzip=False) as server:
        record = wfdb.read_record(
            server.url("db/noise"), layout="uniform", kind="digital"
        )
    np.testing.assert_array_equal(record.signals.values, samples)
    assert server.bytes_served <= sum(map(len, files.values())) + 1000


@pytest.mark.parametrize("window", [{}, {"start": 900_000, "stop": 902_500}])
def test_flac_record_from_http_server_without_ranges(flac_record, window):
    """A server that only sends whole files sends the FLAC file once."""
    samples, files = flac_record
    with DummyHTTPServer(files, allow_gzip=False, allow_range=False) as server:
        record = wfdb.read_record(
            server.url("db/noise"), layout="uniform", kind="digital", **window
        )
    expected = samples[window.get("start") : window.get("stop")]
    np.testing.assert_array_equal(record.signals.values, expected)
    assert server.bytes_served <= sum(map(len, files.values())) + 1000


@pytest.mark.parametrize("window", [{}, {"start": 900_000, "stop": 902_500}])
def test_flac_record_from_http_server_that_sends_short_ranges(
    flac_record, window, monkeypatch
):
    """A server may send less than the range requested."""
    samples, files = flac_record
    send_head = DummyHTTPRequestHandler.send_head

    def limit_range(self):
        requested = self.headers.get("Range")
        if requested is not None:
            start, end = map(int, requested.removeprefix("bytes=").split("-"))
            end = min(end, start + 49_999)
            self.headers.replace_header("Range", f"bytes={start}-{end}")
        return send_head(self)

    monkeypatch.setattr(DummyHTTPRequestHandler, "send_head", limit_range)
    with DummyHTTPServer(files, allow_gzip=False) as server:
        record = wfdb.read_record(
            server.url("db/noise"), layout="uniform", kind="digital", **window
        )
    expected = samples[window.get("start") : window.get("stop")]
    np.testing.assert_array_equal(record.signals.values, expected)


@pytest.mark.parametrize("window", [{}, {"start": 900_000, "stop": 902_500}])
def test_flac_record_from_http_reports_a_failed_download(
    flac_record, window, monkeypatch
):
    """An error while the decoder reads is raised, not replaced or ignored."""
    aiohttp = pytest.importorskip("aiohttp")
    _, files = flac_record
    send_head = DummyHTTPRequestHandler.send_head

    def fail_after_first_part(self):
        requested = self.headers.get("Range")
        if requested is not None and not requested.startswith("bytes=0-"):
            self.send_error(503)
            return b""
        return send_head(self)

    monkeypatch.setattr(DummyHTTPRequestHandler, "send_head", fail_after_first_part)
    with (
        DummyHTTPServer(files, allow_gzip=False) as server,
        pytest.raises(aiohttp.ClientResponseError, match="503"),
    ):
        wfdb.read_record(
            server.url("db/noise"), layout="uniform", kind="digital", **window
        )


@pytest.mark.parametrize("error", [-100_000, 1000])
def test_flac_record_from_http_server_with_wrong_size_and_no_ranges(
    flac_record, error, monkeypatch
):
    """The whole file is used even if HEAD gives another size."""
    samples, files = flac_record
    send_header = DummyHTTPRequestHandler.send_header

    def send_wrong_size(self, name, value):
        if self.command == "HEAD" and name == "Content-Length":
            value = str(int(value) + error) if int(value) > 1_000_000 else value
        send_header(self, name, value)

    monkeypatch.setattr(DummyHTTPRequestHandler, "send_header", send_wrong_size)
    with DummyHTTPServer(files, allow_gzip=False, allow_range=False) as server:
        record = wfdb.read_record(
            server.url("db/noise"), layout="uniform", kind="digital"
        )
    np.testing.assert_array_equal(record.signals.values, samples)


def test_flac_window_from_cloud_storage_is_read_in_blocks(flac_record, monkeypatch):
    """Cloud files are read through the open file of their filesystem."""
    samples, files = flac_record
    filesystem = fsspec.filesystem("memory")
    for path, content in files.items():
        filesystem.pipe(path, content)
    monkeypatch.setattr(wfdb.io._signal, "FLAC_BLOCK_PROTOCOLS", ("memory://",))
    try:
        record = wfdb.read_record(
            "memory://db/noise",
            layout="uniform",
            kind="digital",
            start=900_000,
            stop=902_500,
        )
    finally:
        filesystem.rm("/db", recursive=True)
    np.testing.assert_array_equal(record.signals.values, samples[900_000:902_500])


def test_flac_record_from_http_rejects_a_page_sent_instead_of_a_part(
    flac_record, monkeypatch
):
    """A sign-in page is not taken for part of the file, nor requested again."""
    _, files = flac_record
    send_head = DummyHTTPRequestHandler.send_head

    def send_page_after_first_part(self):
        requested = self.headers.get("Range")
        if requested is not None and not requested.startswith("bytes=0-"):
            self.send_response(200)
            self.send_header("Content-Length", "7")
            self.end_headers()
            return b"sign in"
        return send_head(self)

    monkeypatch.setattr(
        DummyHTTPRequestHandler, "send_head", send_page_after_first_part
    )
    with (
        DummyHTTPServer(files, allow_gzip=False) as server,
        pytest.raises(OSError, match="noise.dat and received 7"),
    ):
        wfdb.read_record(
            server.url("db/noise"),
            layout="uniform",
            kind="digital",
            start=900_000,
            stop=902_500,
        )


def test_pn_dir_on_another_server_names_a_file_that_is_not_flac():
    """The error for a bad FLAC file names its URL on that server."""
    pytest.importorskip("soundfile")
    files = {
        "/db/1.0/flacformats.hea": Path("sample-data/flacformats.hea").read_bytes(),
        **{f"/db/1.0/flacformats.d{i}": b"not FLAC" for i in range(3)},
    }
    with DummyHTTPServer(files, allow_gzip=False) as server:
        wfdb.io.download.set_db_index_url(server.url(""))
        try:
            with (
                pytest.warns(FutureWarning, match="pn_dir is deprecated"),
                pytest.raises(ValueError, match=r"http://.*\.d\d is not a FLAC"),
            ):
                wfdb.rdrecord("flacformats", pn_dir="db/1.0")  # noqa: TID251
        finally:
            wfdb.io.download.set_db_index_url()


@pytest.mark.parametrize("allow_range", [True, False])
@pytest.mark.parametrize("function", ["dl_files", "dl_database", "download_records"])
def test_partial_file_from_another_server_is_completed(
    function, allow_range, monkeypatch, tmp_path
):
    """Only the missing end is appended, and only once for a file of two signals."""
    content = Path("sample-data/100.dat").read_bytes()
    files = {
        "/db/1.0/": b"",
        "/db/1.0/RECORDS": b"100\n",
        "/db/1.0/100.hea": Path("sample-data/100.hea").read_bytes(),
        "/db/1.0/100.dat": content,
    }
    (tmp_path / "100.dat").write_bytes(content[:1000])
    monkeypatch.setattr(wfdb.io.download, "_latest_version", lambda db: "1.0")
    with DummyHTTPServer(files, allow_range=allow_range) as server:
        monkeypatch.setattr(wfdb.io.download, "PN_CONTENT_URL", server.url("/"))
        wfdb.io.download.set_db_index_url(server.url("/"))
        try:
            if function == "dl_files":
                wfdb.dl_files("db", str(tmp_path), ["100.dat", "100.dat"])
            else:
                getattr(wfdb, function)("db", str(tmp_path), records=["100"])
        finally:
            wfdb.io.download.set_db_index_url()
    assert (tmp_path / "100.dat").read_bytes() == content


def test_explicit_http_multi_segment_header_follows_relative_references():
    """A segment header named in an HTTP master stays on the same server."""
    pytest.importorskip("aiohttp")
    source = Path("sample-data/multi-segment/041s")
    files = {f"/db/{path.name}": path.read_bytes() for path in source.glob("*.hea")}
    with DummyHTTPServer(files, allow_gzip=False) as server:
        bundle = wfdb.read_multi_segment_headers(server.url("db/041s"))

    assert bundle.main_header.record_name == "041s"
    assert bundle.signal_header is not None
