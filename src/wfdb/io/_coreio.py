import functools
import inspect
import os
import posixpath
from contextvars import ContextVar

import fsspec

from wfdb._optional import import_optional
from wfdb.io import download
from wfdb.io._deprecation import (
    _is_internal_call,
    _warn_at_caller,
    _warning_wrapper_codes,
)

# Cloud protocols
CLOUD_PROTOCOLS = ["az://", "azureml://", "s3://", "gs://", "memory://", "physionet://"]
READ_URI_PROTOCOLS = CLOUD_PROTOCOLS + ["https://", "http://"]
_pn_dir_warning_active = ContextVar("wfdb_pn_dir_warning_active", default=False)


def warn_deprecated_pn_dir(function):
    """Warn once per public read that locates files with ``pn_dir``."""
    signature = inspect.signature(function)

    @functools.wraps(function)
    def wrapped(*args, **kwargs):
        if _pn_dir_warning_active.get():
            return function(*args, **kwargs)
        if _is_internal_call(inspect.currentframe()):
            return function(*args, **kwargs)
        bound = signature.bind_partial(*args, **kwargs)
        pn_dir = bound.arguments.get("pn_dir")
        if pn_dir is None:
            return function(*args, **kwargs)
        location = next(
            (
                bound.arguments[name]
                for name in ("path", "record_name", "file_name")
                if name in bound.arguments
            ),
            None,
        )
        if location is not None:
            try:
                location_text = os.fspath(location)
            except TypeError:
                location_text = None
            if location_text is not None and (
                location_text.startswith(tuple(READ_URI_PROTOCOLS))
                or location_text.endswith(".wfdb")
            ):
                return function(*args, **kwargs)

        replacement = _pn_dir_replacement(
            location,
            pn_dir,
            bound.arguments.get("annotator") or bound.arguments.get("extension"),
        )
        if replacement is None:
            message = (
                "pn_dir is deprecated; pass a complete path or URI to the "
                "reader instead"
            )
        else:
            message = f"pn_dir is deprecated; use {replacement!r} as the path instead"
        _warn_at_caller(message, FutureWarning)
        token = _pn_dir_warning_active.set(True)
        try:
            return function(*args, **kwargs)
        finally:
            _pn_dir_warning_active.reset(token)

    _warning_wrapper_codes.add(wrapped.__code__)
    return wrapped


def _pn_dir_replacement(location, pn_dir, annotator):
    """Suggest the corresponding explicit URL without making a network request."""
    if location is None or not isinstance(pn_dir, str):
        return None
    try:
        location = os.fspath(location)
    except TypeError:
        return None
    if not isinstance(location, str):
        return None
    if os.path.isabs(location):
        return None
    location = location.lstrip("/")
    database = pn_dir.strip("/")
    if "." not in database:
        slug, _, rest = database.partition("/")
        database = posixpath.join(slug, "latest", rest)
    if isinstance(annotator, str) and not location.endswith("." + annotator):
        location += "." + annotator
    if download.config.db_index_url.rstrip("/") == download.PN_INDEX_URL.rstrip("/"):
        return "physionet://" + posixpath.join(database, location)
    if "/latest/" in "/" + database + "/":
        return None
    return posixpath.join(download.config.db_index_url, database, location)


def _check_source_pn_dir(path, pn_dir):
    """Reject ambiguous source locations before opening a remote file."""
    if pn_dir is not None and os.fspath(path).startswith(tuple(READ_URI_PROTOCOLS)):
        raise ValueError("pn_dir cannot be used with a URI in the first argument")


def _fsspec_open(path, mode="rb", **kwargs):
    """Open a local path, cloud URI, or HTTP URL with `fsspec.open`.

    Files with a `physionet://` URI are read in parts as they are needed,
    with HTTP range requests, instead of being downloaded in full, and
    without progress bars.

    Parameters
    ----------
    path : str
        The local path or cloud URI.
    mode : str, optional
        The mode to open the file in.
    kwargs : dict, optional
        Passed to `fsspec.open`.

    Returns
    -------
    fsspec.core.OpenFile
        The file to open, as a context manager.

    """
    if os.fspath(path).startswith("physionet://"):
        import_optional("physionet", "cloud", "Reading physionet:// URIs")
        kwargs = {**download.PHYSIONET_OPEN_OPTIONS, **kwargs}
    elif os.fspath(path).startswith(("https://", "http://")):
        import_optional("aiohttp", "cloud", "Reading HTTP URLs")
        # Byte ranges refer to the uncompressed file, even when the server
        # would otherwise gzip its response.
        kwargs["headers"] = {
            **kwargs.get("headers", {}),
            "Accept-Encoding": "identity",
        }
    return fsspec.open(path, mode, **kwargs)


def _split_path(record_name):
    """Split a local path or read URI into its directory and base name.

    Unlike `os.path.split`, this keeps the protocol of a URI intact if the URI
    has no directory, so that "memory://100" gives "memory://" and "100".

    Parameters
    ----------
    record_name : str or os.PathLike
        The local path or cloud URI.

    Returns
    -------
    dir_name : str
        The local directory or cloud URI of the directory.
    base_name : str
        The last component of the path.

    """
    path = os.fspath(record_name)
    if any(path.startswith(proto) for proto in READ_URI_PROTOCOLS):
        protocol, separator, location = path.partition("://")
        dir_name, base_name = posixpath.split(location)
        return protocol + separator + dir_name, base_name
    return os.path.split(path)


def _open_input_file(path, **kwargs):
    """Open a local file or remote URI to read in binary mode.

    A file at a cloud URI, such as a `physionet://` URI, is read as it is
    needed (for `physionet://`, with HTTP range requests), so that reading
    only the start of a file does not fetch the rest. It can be sought and
    sized like a local file.

    Parameters
    ----------
    path : str or os.PathLike
        The path of a local file, or a cloud URI.
    kwargs : dict, optional
        Options passed to `fsspec.open` for remote files.

    Returns
    -------
    file
        The open file.

    """
    path = os.fspath(path)
    if any(path.startswith(proto) for proto in READ_URI_PROTOCOLS):
        return _fsspec_open(path, "rb", **kwargs).open()
    return open(path, "rb")


def _join_path(dir_name, file_name):
    """Join a local directory or read URI with a file name.

    URIs always use forward slashes, regardless of the operating system.

    Parameters
    ----------
    dir_name : str
        The local directory or cloud URI.
    file_name : str
        The name of the file.

    Returns
    -------
    str
        The path or URI of the file.

    """
    if any(dir_name.startswith(proto) for proto in READ_URI_PROTOCOLS):
        return posixpath.join(dir_name, file_name)
    return os.path.join(dir_name, file_name)


def _open_file(
    pn_dir,
    file_name,
    mode="r",
    *,
    buffering=-1,
    encoding=None,
    errors=None,
    newline=None,
    check_access=False,
):
    """Open a data file as a random-access file object.

    See the documentation of `open` and `wfdb.io._url.openurl` for details
    about the `mode`, `buffering`, `encoding`, `errors`, and `newline`
    parameters.

    Parameters
    ----------
    pn_dir : str or None
        The PhysioNet database directory where the file is stored, or None
        if file_name is a local or cloud path.
    file_name : str
        The name of the file, either as a local filesystem path or cloud
        URL (if `pn_dir` is None) or a PhysioNet URL path
        (if `pn_dir` is a string.)
    mode : str, optional
        The standard I/O mode for the file ("r" by default).  If `pn_dir`
        is not None, this must be "r", "rt", or "rb".
    buffering : int, optional
        Buffering policy for a file in `pn_dir`. Other files use the buffering
        of their fsspec filesystem, which can reject this argument.
    encoding : str, optional
        Name of character encoding used in text mode.
    errors : str, optional
        Error handling strategy used in text mode.
    newline : str, optional
        Newline translation mode used in text mode.
    check_access : bool, optional
        If true, raise an exception immediately if the file does not
        exist or is not accessible.

    """
    if pn_dir is None:
        return _fsspec_open(
            file_name,
            mode,
            encoding=encoding,
            errors=errors,
            newline=newline,
        )
    else:
        # check to make sure a cloud path isn't being passed under pn_dir
        if any(pn_dir.startswith(proto) for proto in READ_URI_PROTOCOLS):
            raise ValueError(
                "Cloud paths should be passed under record_name, not under pn_dir"
            )

        return download._open_pn_file(
            pn_dir,
            file_name,
            mode,
            buffering=buffering,
            encoding=encoding,
            errors=errors,
            newline=newline,
            check_access=check_access,
        )
