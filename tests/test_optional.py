"""Tests for the error messages about missing optional dependencies."""

import ast
import importlib.metadata
import sys
from pathlib import Path

import numpy as np
import pytest
from packaging.requirements import Requirement

import wfdb
from wfdb._optional import import_optional


@pytest.fixture
def missing(monkeypatch):
    """Make the given top-level packages impossible to import."""

    def hide(*packages):
        for name in list(sys.modules):
            if name.partition(".")[0] in packages:
                monkeypatch.delitem(sys.modules, name)
        for package in packages:
            monkeypatch.setitem(sys.modules, package, None)

    return hide


@pytest.mark.parametrize(
    ("module", "extra"),
    [("matplotlib.pyplot", "plot"), ("physionet", "cloud"), ("aiohttp", "cloud")],
)
def test_missing_package_names_the_extra(missing, module, extra):
    missing(module.partition(".")[0])
    with pytest.raises(ImportError, match=rf"pip install 'wfdb\[{extra}\]'"):
        import_optional(module, extra, "Testing")


def test_missing_dependency_of_the_package_is_not_masked(monkeypatch):
    def broken_import(name):
        raise ModuleNotFoundError("No module named 'kiwisolver'", name="kiwisolver")

    monkeypatch.setattr("importlib.import_module", broken_import)
    with pytest.raises(ImportError, match="kiwisolver") as excinfo:
        import_optional("matplotlib.pyplot", "plot", "Testing")
    assert "wfdb[plot]" not in str(excinfo.value)


def test_other_import_error_of_the_package_is_not_masked(monkeypatch):
    def broken_import(name):
        raise ImportError("cannot import name 'foo' from 'matplotlib'", name=name)

    monkeypatch.setattr("importlib.import_module", broken_import)
    with pytest.raises(ImportError, match="cannot import name") as excinfo:
        import_optional("matplotlib.pyplot", "plot", "Testing")
    assert "wfdb[plot]" not in str(excinfo.value)


def test_plot_items_without_matplotlib(missing):
    missing("matplotlib")
    with pytest.raises(ImportError, match=r"^Plotting requires .*wfdb\[plot\]"):
        wfdb.plot_items(signal=np.zeros(10))


def test_physionet_uri_without_physionet(missing):
    missing("physionet")
    with pytest.raises(ImportError, match=r"physionet:// URIs .*wfdb\[cloud\]"):
        wfdb.read_header("physionet://mitdb/1.0.0/100")


def test_http_url_without_aiohttp(missing):
    missing("aiohttp")
    with pytest.raises(ImportError, match=r"HTTP URLs .*wfdb\[cloud\]"):
        wfdb.read_header("http://127.0.0.1:9/db/100")


def test_list_databases_without_physionet(missing):
    missing("physionet")
    with pytest.raises(ImportError, match=r"wfdb\[cloud\]"):
        wfdb.list_databases()


def _optional_imports():
    """Find every call of import_optional in the package, with its arguments."""
    calls = set()
    for path in Path("src/wfdb").rglob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(), str(path))):
            if (
                isinstance(node, ast.Call)
                and getattr(node.func, "id", None) == "import_optional"
            ):
                module, extra = (arg.value for arg in node.args[:2])
                calls.add((module, extra))
    return sorted(calls)


@pytest.mark.parametrize(("module", "extra"), _optional_imports())
def test_extra_installs_the_imported_package(module, extra):
    """Each import_optional call names an extra that installs its package."""
    package = module.partition(".")[0]
    distributions = importlib.metadata.packages_distributions().get(package)
    if not distributions:
        pytest.skip(f"{package} is not installed, so its distribution is unknown")
    in_extra = {
        Requirement(requirement).name.lower()
        for requirement in importlib.metadata.requires("wfdb")
        if Requirement(requirement).marker
        and Requirement(requirement).marker.evaluate({"extra": extra})
    }
    assert {name.lower() for name in distributions} & in_extra
