import importlib.util
import shutil
from pathlib import Path

import pytest
import requests

from wfdb.io._url import NetFileError

# Errors that mean PhysioNet is unreachable or too slow (not that a test failed)
NETWORK_ERRORS = (
    # Raised by the physionet package, for example when looking up a version
    ConnectionError,
    requests.exceptions.ConnectionError,
    requests.exceptions.ChunkedEncodingError,
    requests.exceptions.Timeout,
)


def is_network_error(exc):
    """Whether an exception means that PhysioNet is not available right now."""
    if isinstance(exc, NETWORK_ERRORS):
        return True
    # Server errors (for example 502 Bad Gateway) and rate limiting, but not errors
    # like 404 or 403 which indicate a real problem
    if isinstance(exc, NetFileError):
        status = exc.status_code
    else:
        # requests' HTTPError and the physionet package's API errors
        status = getattr(getattr(exc, "response", None), "status_code", None)
    return status is not None and (status >= 500 or status == 429)


@pytest.fixture(scope="class")
def temp_path(tmp_path_factory):
    """Temporary directory (as a string) that is shared by all tests in a class."""
    return str(tmp_path_factory.mktemp("wfdb"))


@pytest.fixture
def undefined_wabp(tmp_path):
    """A copy of 12726.wabp without its definition of type 42.

    The file starts with a comment that defines type 42 as CAL. Without it,
    its 45 type 42 annotations have a code with no standard label.
    """
    data = Path("sample-data/12726.wabp").read_bytes()
    definition = b"\x00\x58\x12\xfc42 CAL Calibration"
    assert data.startswith(definition)
    path = tmp_path / "12726.wabp"
    path.write_bytes(data[len(definition) :])
    shutil.copy("sample-data/12726.hea", tmp_path / "12726.hea")
    return path


@pytest.fixture(params=["local", pytest.param("physionet", marks=pytest.mark.network)])
def source(request):
    """Run a test with local files, and (as a "network" test) with PhysioNet."""
    return request.param


def pytest_runtest_setup(item):
    """Skip tests that need PhysioNet if the cloud extra is not installed."""
    if item.get_closest_marker("network") and not importlib.util.find_spec("physionet"):
        pytest.skip("PhysioNet tests need the cloud extra (physionet is missing)")


@pytest.hookimpl(wrapper=True)
def pytest_runtest_makereport(item, call):
    """Report tests marked as "network" as skipped if the network fails."""
    report = yield
    if (
        call.when == "call"
        and report.failed
        and call.excinfo is not None
        and is_network_error(call.excinfo.value)
        and item.get_closest_marker("network")
    ):
        report.outcome = "skipped"
        report.longrepr = (
            str(item.path),
            item.location[1] + 1,
            f"Skipped: network error: {call.excinfo.value}",
        )
    return report
