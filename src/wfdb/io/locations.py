"""Explicit local record lookup without changing reader path semantics."""

import os
from collections.abc import Iterable
from pathlib import Path


def find_record(
    record_name: str | os.PathLike[str],
    *,
    search_path: Iterable[str | os.PathLike[str]],
) -> Path:
    """Find a local WFDB record in an ordered list of directories.

    The first directory containing ``record_name.hea`` or
    ``record_name.wfdb`` wins. A complete ``.hea`` or ``.wfdb`` filename is
    also accepted. The returned absolute path is a record stem for a header
    or the archive filename. This function checks for the header or archive;
    it does not check referenced signal or annotation files.

    Parameters
    ----------
    record_name : str or os.PathLike
        Relative record stem, ``.hea`` filename, or ``.wfdb`` archive name.
    search_path : iterable of str or os.PathLike
        Local directories to search, in priority order. A single string is
        not accepted; pass a list or tuple containing it.

    Returns
    -------
    pathlib.Path
        Absolute record stem or archive path for use with a WFDB reader.

    Raises
    ------
    FileNotFoundError
        No directory in ``search_path`` contains the record.

    """
    name = os.fspath(record_name)
    if "://" in name:
        raise ValueError("record_name must be a relative local path")
    relative = Path(name)
    if relative == Path(".") or relative.is_absolute() or ".." in relative.parts:
        raise ValueError("record_name must stay within each search directory")
    if isinstance(search_path, (str, bytes, os.PathLike)):
        raise TypeError("search_path must be an iterable of directories")
    roots = tuple(os.fspath(directory) for directory in search_path)
    if any(not isinstance(root, str) for root in roots):
        raise TypeError("search_path entries must be strings or path-like objects")
    if any("://" in root for root in roots):
        raise ValueError("search_path must contain local directories")
    directories = tuple(Path(directory).expanduser().absolute() for directory in roots)
    if not directories:
        raise ValueError("search_path must contain at least one directory")

    for directory in directories:
        candidate = directory / relative
        if relative.suffix == ".hea":
            if candidate.is_file():
                return candidate.with_suffix("")
        elif relative.suffix == ".wfdb":
            if candidate.is_file():
                return candidate
        else:
            if Path(f"{candidate}.hea").is_file():
                return candidate
            if Path(f"{candidate}.wfdb").is_file():
                return Path(f"{candidate}.wfdb")

    searched = ", ".join(str(directory) for directory in directories)
    raise FileNotFoundError(f"Record {name!r} not found; searched: {searched}")


def wfdb_search_path() -> tuple[str, ...]:
    """Return local directories from an explicitly set ``WFDB`` variable.

    This supports the OS path separator and empty components, which mean the
    current directory. The C library also supports URLs, whitespace-separated
    paths, and indirect path files; those forms are not parsed here. An entry
    containing whitespace must name an existing local directory. Calling this
    function is optional and does not change where WFDB readers search.

    Returns
    -------
    tuple of str
        Local search directories, or an empty tuple when ``WFDB`` is unset.

    Raises
    ------
    ValueError
        ``WFDB`` uses a C path feature this helper cannot parse.

    """
    value = os.environ.get("WFDB")
    if value is None:
        return ()
    if value.startswith("@") or "://" in value:
        raise ValueError(
            "WFDB contains an indirect path or URL; pass local directories "
            "explicitly to find_record"
        )
    directories = tuple(part or "." for part in value.split(os.pathsep))
    if any(
        any(char.isspace() for char in directory) and not Path(directory).is_dir()
        for directory in directories
    ):
        raise ValueError(
            "WFDB may contain whitespace-separated entries; use os.pathsep "
            "or pass directories explicitly to find_record"
        )
    return directories
