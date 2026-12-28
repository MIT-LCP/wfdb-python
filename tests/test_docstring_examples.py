"""The examples in the API reference use the current API, not the legacy names."""

import importlib
import inspect
import re
from pathlib import Path

import pytest

DOCS = Path(__file__).resolve().parent.parent / "docs"

# The Legacy page documents the legacy API, so its examples may use it.
PAGES = ["io.rst", "processing.rst", "plot.rst", "convert.rst"]

LEGACY = {
    r"\b(rdrecord|rdsamp)\s*\(": "read_record",
    r"\brdann\s*\(": "read_annotations",
    r"\brdheader\s*\(": "read_header",
    r"\bwrsamp\s*\(": "write_signals or write_record",
    r"\bwrann\s*\(": "write_annotations",
    r"\bsigavg\s*\(": "average_beats",
    r"\.(p_signal|d_signal)\b": "RecordData.signals.values",
    r"\.sig_name\b": "metadata.channels[i].logical.name",
}

# Legacy keyword arguments. Some documented functions, such as the converters,
# still take these themselves, so an example may pass them to those functions.
LEGACY_KEYWORDS = {
    "pn_dir": 'a "physionet://" path',
    "sampfrom": "start",
    "sampto": "stop",
}

_DIRECTIVE = re.compile(
    r"^\.\. (currentmodule|py:module|autofunction|autoclass|automodule)::[ \t]*(\S+)"
    r"((?:\n[ \t]+\S[^\n]*)*)",
    re.MULTILINE,
)
_ALL = object()


def _members_option(block):
    """Return the names in a directive's :members: option, _ALL, or None."""
    match = re.search(r":members:([^:]*)", block)
    if match is None:
        return None
    names = [name for name in re.split(r"[\s,]+", match.group(1)) if name]
    return names or _ALL


def _resolve(name, module):
    """Import a dotted name, relative to the current module if it isn't absolute."""
    for candidate in ([f"{module}.{name}"] if module else []) + [name]:
        parts = candidate.split(".")
        for split in range(len(parts), 0, -1):
            try:
                obj = importlib.import_module(".".join(parts[:split]))
            except ImportError:
                continue
            try:
                for attribute in parts[split:]:
                    obj = getattr(obj, attribute)
            except AttributeError:
                break
            return obj
    raise LookupError(f"cannot find {name} (current module {module})")


def _public_names(obj):
    if inspect.ismodule(obj):
        return getattr(obj, "__all__", None) or [
            name
            for name, value in vars(obj).items()
            if not name.startswith("_")
            and (inspect.isfunction(value) or inspect.isclass(value))
            and value.__module__ == obj.__name__
        ]
    return [name for name in vars(obj) if not name.startswith("_")]


def _function(value):
    value = getattr(value, "__func__", value)
    if isinstance(value, property):
        value = value.fget
    return value


def _documented():
    """Yield the name and object of everything the API pages document."""
    seen = set()
    for page in PAGES:
        module = None
        for match in _DIRECTIVE.finditer((DOCS / page).read_text()):
            directive, name, block = match.groups()
            if directive in ("currentmodule", "py:module"):
                module = name
                continue
            obj = _resolve(name, module)
            entries = [] if directive == "automodule" else [(name, obj)]
            members = _members_option(block)
            if members is _ALL:
                members = _public_names(obj)
            for member in members or []:
                entries.append((f"{name}.{member}", _function(getattr(obj, member))))
            for entry_name, entry in entries:
                if id(entry) not in seen and inspect.getdoc(entry):
                    seen.add(id(entry))
                    yield entry_name, entry


def _example_lines(docstring):
    for line in docstring.splitlines():
        stripped = line.strip()
        if stripped.startswith((">>>", "...")):
            yield stripped


def test_api_pages_document_objects():
    """The scan below finds the documented objects."""
    names = {name for name, _ in _documented()}
    assert len(names) > 50
    assert {"read_record", "write_signals", "xqrs_detect"} <= {
        name.rsplit(".", 1)[-1] for name in names
    }


def _parameters(obj):
    try:
        return set(inspect.signature(obj).parameters)
    except (TypeError, ValueError):
        return set()


def _parameters_by_name():
    """Map the short name of each documented callable to its parameters."""
    parameters = {}
    for name, obj in _documented():
        if callable(obj):
            short = name.rsplit(".", 1)[-1]
            parameters[short] = parameters.get(short, set()) | _parameters(obj)
    return parameters


def _statements(docstring):
    """Join each example statement with its continuation lines."""
    statement = None
    for line in _example_lines(docstring):
        if line.startswith(">>>"):
            if statement is not None:
                yield statement
            statement = line
        elif statement is not None:
            statement += "\n" + line
    if statement is not None:
        yield statement


@pytest.mark.parametrize(
    ("name", "obj"),
    [(n, o) for n, o in _documented() if any(_example_lines(inspect.getdoc(o)))],
    ids=lambda value: value if isinstance(value, str) else "",
)
def test_examples_use_current_api(name, obj):
    """Examples in the API reference don't use the legacy names."""
    parameters = _parameters_by_name()
    problems = []
    for statement in _statements(inspect.getdoc(obj)):
        for pattern, replacement in LEGACY.items():
            if re.search(pattern, statement):
                problems.append(f"{statement!r} (use {replacement})")
        # A keyword is allowed if a documented function called in the statement
        # takes it, as the converters still take pn_dir, sampfrom and sampto.
        called = set(re.findall(r"(\w+)\s*\(", statement))
        allowed = set().union(*(parameters.get(call, set()) for call in called))
        for keyword, replacement in LEGACY_KEYWORDS.items():
            if keyword not in allowed and re.search(rf"\b{keyword}\s*=", statement):
                problems.append(f"{statement!r} (use {replacement})")
    assert not problems, f"{name}:\n  " + "\n  ".join(problems)
