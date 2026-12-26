"""Check WFDB records before sharing them."""

import os
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit, urlunsplit

import requests

from wfdb.io import _coreio, _signal
from wfdb.io.archive import WFDBArchive, is_archive_path
from wfdb.io.header import HeaderSyntaxError, _decode_header_bytes
from wfdb.io.record import (
    MultiRecord,
    _parse_header_content,
    _rdrecord,
    rdheader,
    rdrecord,
)


@dataclass(frozen=True)
class CheckIssue:
    """A problem found while checking a WFDB record.

    Attributes
    ----------
    path : pathlib.Path or str
        The header or signal file associated with the problem. For an archive,
        this is the path or URI of the ``.wfdb`` file.
    code : str
        A stable identifier for the kind of problem.
    message : str
        A human-readable description of the problem.
    """

    path: Path | str
    code: str
    message: str


class _Source:
    """Read a record from a directory or an open .wfdb archive."""

    def __init__(self, path, archive=None, main_name=None):
        self.path = path if _is_remote(path) else path.resolve()
        self.archive = archive
        self.main_name = main_name

    def key(self, name):
        return (self.path, name)

    def header_path(self, name):
        return self.path if self.archive else self._path(f"{name}.hea")

    def signal_path(self, name):
        return self.path if self.archive else self._path(name)

    def _path(self, name):
        if _is_remote(self.path):
            return _coreio._join_path(self.path, name)
        return self.path / name

    def header_exists(self, name):
        return self.exists(f"{name}.hea")

    def exists(self, name):
        if self.archive:
            return self.archive.exists(name)
        path = self._path(name)
        if _is_remote(path):
            if path.startswith(("http://", "https://")):
                # fsspec's isfile() turns every HTTP error into False. Read
                # only response headers, so 404 remains distinct from errors.
                with requests.get(
                    path,
                    headers={"Range": "bytes=0-0", "Accept-Encoding": "identity"},
                    stream=True,
                    timeout=(5, 30),
                ) as response:
                    if response.status_code == 404:
                        return False
                    if response.status_code == 416:
                        # An empty file cannot satisfy a one-byte range.
                        return True
                    response.raise_for_status()
                    return True
            remote_file = _coreio._fsspec_open(path)
            return remote_file.fs.isfile(remote_file.path)
        return path.is_file()

    def is_symlink(self, name):
        if self.archive:
            return self.archive.is_symlink(name)
        if _is_remote(self.path):
            return False
        return self._path(name).is_symlink()

    def file_size(self, name):
        if self.archive:
            return self.archive.file_size(name)
        path = self._path(name)
        if _is_remote(path):
            remote_file = _coreio._fsspec_open(path)
            return remote_file.fs.size(remote_file.path)
        return path.stat().st_size

    def read_header(self, name):
        if self.archive:
            archive_name = None if name == self.main_name else name
            return _parse_header_content(self.archive.read_header(archive_name))
        return rdheader(str(self._path(name)))

    def header_text(self, name):
        if self.archive:
            archive_name = None if name == self.main_name else name
            return self.archive.read_header(archive_name)
        path = self.header_path(name)
        if _is_remote(path):
            with _coreio._fsspec_open(path, "rb") as header:
                return _decode_header_bytes(header.read())
        return _decode_header_bytes(path.read_bytes())

    def read_first_frame(self, name):
        if not self.archive:
            rdrecord(str(self._path(name)), sampto=1, physical=False)
            return
        # Read a segment using the already-open archive. Passing the archive
        # path to rdrecord would only read the master's first segment.
        _rdrecord(
            record_name=name,
            sampfrom=0,
            sampto=1,
            channels=None,
            physical=False,
            pn_dir=None,
            m2s=True,
            smooth_frames=True,
            ignore_skew=False,
            return_res=64,
            force_channels=True,
            channel_names=None,
            warn_empty=False,
            wfdb_archive=self.archive,
        )

    def issue(self, name, code, message, file_name=None):
        if self.archive:
            target = file_name or f"{name}.hea"
            if _is_remote(self.path):
                message = message.replace(self.path, _display_path(self.path))
            return CheckIssue(_display_path(self.path), code, f"{target}: {message}")
        path = self.signal_path(file_name) if file_name else self.header_path(name)
        return CheckIssue(path, code, message)

    def missing_is_definite(self):
        return (
            bool(self.archive)
            or not _is_remote(self.path)
            or self.path.startswith(("http://", "https://"))
        )

    def missing_message(self, subject):
        if self.missing_is_definite():
            return f"{subject} is missing"
        return f"{subject} is missing or could not be read"


def check_record(record_name):
    """Check one WFDB record and return its problems.

    The header is parsed with the normal WFDB reader. The check verifies
    record and segment names, multi-segment channel counts, fixed-layout
    signals, referenced files, the
    minimum size of uncompressed signal files, and the first signal frame.
    It does not scan all samples or annotations. Both ordinary records and
    ``.wfdb`` archives use the same checks.

    Parameters
    ----------
    record_name : str or pathlib.Path
        Local path or remote URI, with no extension or with ``.hea`` or
        ``.wfdb``. A URI with query parameters is supported for archives,
        but not for ordinary records, which refer to separate files.

    Returns
    -------
    list of CheckIssue
        Problems found. An empty list means that these checks passed.

    Examples
    --------
    >>> import wfdb
    >>> wfdb.check_record("sample-data/100")
    []
    """
    if _is_remote(record_name):
        uri = str(record_name)
        parts = urlsplit(uri)
        if parts.fragment:
            raise ValueError("URI fragments are not supported")
        if is_archive_path(uri):
            issues = []
            _check_archive(uri, issues)
            return issues
        if parts.query:
            raise ValueError("Query parameters are only supported for .wfdb archives")
        directory, name = _coreio._split_path(uri)
        if name.endswith(".hea"):
            name = name[:-4]
        if not name or Path(name).suffix:
            raise ValueError("Expected a record name, .hea file, or .wfdb archive")
        issues = []
        _check_record(_Source(directory), name, issues, {}, set())
        return issues

    path = Path(record_name)
    if path.suffix == ".hea":
        path = path.with_suffix("")
    if path.suffix not in ("", ".wfdb"):
        raise ValueError("Expected a record name, .hea file, or .wfdb archive")

    issues = []
    if path.suffix == ".wfdb":
        _check_archive(path, issues)
    else:
        source = _Source(path.parent)
        _check_record(source, path.name, issues, {}, set())
    return issues


def check_dataset(directory, ignore=None):
    """Check every WFDB header and archive below a local directory.

    Parameters
    ----------
    directory : str or pathlib.Path
        Root directory of the dataset to check.
    ignore : callable, optional
        A function that chooses which records to check. It is given the path
        of each folder and file below `directory`, relative to it, and returns
        True to skip it. Headers and archives that are skipped are not checked,
        and the contents of a skipped folder are not read. Files that a checked
        record refers to are still checked, even if `ignore` would skip them:
        its signal files, and its segments if it is a multi-segment record.

    Returns
    -------
    list of CheckIssue
        Problems found across all records.

    Examples
    --------
    Skip version control folders:

    >>> import wfdb
    >>> issues = wfdb.check_dataset(
    ...     "sample-data", ignore=lambda path: ".git" in path.parts
    ... )

    """
    directory = Path(directory)
    if not directory.is_dir():
        raise NotADirectoryError(directory)

    headers, archives = _dataset_files(directory, ignore)
    issues = []
    checked = {}
    for header in headers:
        source = _Source(header.parent)
        _check_record(source, header.stem, issues, checked, set())
    for archive in archives:
        _check_archive(archive, issues)
    return issues


def _dataset_files(directory, ignore):
    """List the headers and archives below a directory, in sorted order."""
    headers = []
    archives = []
    for folder, subfolders, files in os.walk(directory):
        folder = Path(folder)
        relative = folder.relative_to(directory)
        if ignore is not None:
            subfolders[:] = [name for name in subfolders if not ignore(relative / name)]
        for name in files:
            if ignore is not None and ignore(relative / name):
                continue
            if name.endswith(".hea"):
                headers.append(folder / name)
            elif name.endswith(".wfdb"):
                archives.append(folder / name)
    return sorted(headers), sorted(archives)


def _check_archive(path, issues):
    if not _is_remote(path) and path.is_symlink():
        issues.append(CheckIssue(path, "symlink", "Archive is a symbolic link"))
        return
    try:
        with WFDBArchive(path) as archive:
            for entry in archive.namelist():
                if archive.is_symlink(entry):
                    issues.append(
                        CheckIssue(
                            _display_path(path), "symlink", f"{entry}: symbolic link"
                        )
                    )
                    return
            name = Path(archive.header_file_name()).stem
            source = _Source(path, archive, name)
            _check_record(source, name, issues, {}, set())
    except FileNotFoundError:
        issues.append(
            CheckIssue(
                _display_path(path),
                "archive",
                "Archive was not found or could not be accessed",
            )
        )
    except Exception as exc:
        message = str(exc)
        if _is_remote(path):
            message = message.replace(path, _display_path(path))
        issues.append(CheckIssue(_display_path(path), "archive", message))


def _is_remote(path):
    return str(path).startswith(tuple(_coreio.READ_URI_PROTOCOLS))


def _display_path(path):
    if not _is_remote(path):
        return path
    parts = urlsplit(path)
    return urlunsplit((parts.scheme, parts.netloc, parts.path, "", ""))


def _check_record(
    source, name, issues, checked, active, expected_len=None, is_segment=False
):
    key = source.key(name)
    if key in active:
        issues.append(source.issue(name, "cycle", "Segment reference cycle"))
        return None
    if key in checked:
        header = checked[key]
        _check_segment_length(source, name, header, expected_len, issues)
        if is_segment and isinstance(header, MultiRecord):
            issues.append(
                source.issue(
                    name, "nested_segment", "A segment cannot be multi-segment"
                )
            )
        return header

    missing_code = "missing_segment" if is_segment else "header"
    unavailable_code = "segment_unavailable" if is_segment else "header"
    try:
        header_exists = source.header_exists(name)
    except Exception as exc:
        issues.append(
            source.issue(
                name, unavailable_code, f"Header file could not be read: {exc}"
            )
        )
        checked[key] = None
        return None
    if not header_exists:
        code = missing_code if source.missing_is_definite() else unavailable_code
        issues.append(source.issue(name, code, source.missing_message("Header file")))
        checked[key] = None
        return None
    if source.is_symlink(f"{name}.hea"):
        issues.append(source.issue(name, "symlink", "Header is a symbolic link"))
        checked[key] = None
        return None

    active.add(key)
    try:
        try:
            header = source.read_header(name)
        except Exception as exc:
            message = _describe_header_error(source, name, exc)
            issues.append(source.issue(name, "header", message))
            checked[key] = None
            return None
        checked[key] = header

        if header.record_name != name:
            issues.append(
                source.issue(
                    name,
                    "record_name",
                    f"Header names {header.record_name!r}; expected {name!r}",
                )
            )
        _check_segment_length(source, name, header, expected_len, issues)

        if isinstance(header, MultiRecord):
            if is_segment:
                issues.append(
                    source.issue(
                        name, "nested_segment", "A segment cannot be multi-segment"
                    )
                )
            else:
                _check_segments(source, name, header, issues, checked, active)
        else:
            _check_signals(source, name, header, issues)
        return header
    finally:
        active.remove(key)


def _describe_header_error(source, name, error):
    """Give line and field context for common malformed header references."""
    if not isinstance(error, HeaderSyntaxError):
        return str(error)
    # The line-based hints below apply only to classic headers
    if str(error).startswith("invalid JSON header"):
        return str(error)
    try:
        lines = [
            (number, line.strip())
            for number, line in enumerate(source.header_text(name).splitlines(), 1)
            if line.strip() and not line.lstrip().startswith("#")
        ]
    except Exception:
        return str(error)
    if not lines:
        return str(error)

    signal_lines = [
        (line_number, value.split()[0])
        for line_number, value in lines[1:]
        if len(value.split()) >= 3 and "/" in value.split()[0]
    ]
    number, line = lines[0]
    token = line.split()[0]
    parts = token.split("/")
    expected_token = None
    if len(parts) >= 2 and parts[-2] == name and parts[-1].isdigit():
        if len(parts) >= 3:
            expected_token = f"{name}/{parts[-1]}"
    elif len(parts) >= 2 and parts[-1] == name:
        expected_token = name
    elif "record line" in str(error) and len(parts) >= 2 and not parts[-1].isdigit():
        expected_token = name
    if expected_token is not None and token != expected_token:
        message = (
            f"line {number}: record name {token!r} contains a directory "
            f"prefix; expected {expected_token!r} to match the header filename"
        )
        if signal_lines:
            message += "; " + _describe_signal_paths(source, signal_lines)
        return message
    if "record line" in str(error):
        return f"line {number}: {error}; record line is {line!r}"
    if "signal line" in str(error) and signal_lines:
        return _describe_signal_paths(source, signal_lines)
    return str(error)


def _describe_signal_paths(source, signal_lines):
    """Describe signal filenames that retain an obsolete directory prefix."""
    first_line = signal_lines[0][0]
    example_file = next(
        (
            file_name
            for _, file_name in signal_lines
            if _hint_exists(source, Path(file_name).name)
        ),
        signal_lines[0][1],
    )
    basename = Path(example_file).name
    location = (
        f"line {first_line}"
        if len(signal_lines) == 1
        else f"lines {first_line}-{signal_lines[-1][0]}"
    )
    message = (
        f"{location}: {len(signal_lines)} signal file "
        f"{'reference contains' if len(signal_lines) == 1 else 'references contain'} a "
        f"directory prefix (e.g. {example_file!r}); "
    )
    if _hint_exists(source, basename):
        return message + f"{basename!r} is beside the header; remove the prefix"
    return message + f"use {basename!r} if the file is beside the header"


def _hint_exists(source, name):
    """Do not lose the original header error if an optional lookup fails."""
    try:
        return source.exists(name)
    except Exception:
        return False


def _check_segment_length(source, name, header, expected_len, issues):
    if (
        header is not None
        and expected_len is not None
        and header.sig_len != expected_len
        # A layout header may leave out its length of 0
        and not (expected_len == 0 and header.sig_len is None)
    ):
        issues.append(
            source.issue(
                name,
                "segment_length",
                f"Segment has {header.sig_len} samples; parent declares {expected_len}",
            )
        )


def _check_segments(source, name, header, issues, checked, active):
    if len(header.seg_name) != header.n_seg:
        issues.append(
            source.issue(name, "segments", "Segment count does not match header")
        )
    if sum(header.seg_len) != header.sig_len:
        issues.append(
            source.issue(name, "length", "Segment lengths do not sum to record length")
        )

    reference_signals = None
    reported_master_count = False
    for index, (segment, segment_len) in enumerate(
        zip(header.seg_name, header.seg_len)
    ):
        if segment == "~":
            continue
        child = _check_record(
            source, segment, issues, checked, active, segment_len, is_segment=True
        )
        if child is None or isinstance(child, MultiRecord):
            continue

        defines_master_channels = header.layout == "fixed" or (
            header.layout == "variable" and index == 0
        )
        if (
            defines_master_channels
            and child.n_sig != header.n_sig
            and not reported_master_count
        ):
            role = "layout header" if header.layout == "variable" else "segment"
            issues.append(
                source.issue(
                    name,
                    "segment_channels",
                    f"Master header declares {header.n_sig} channels; "
                    f"{role} {segment!r} declares {child.n_sig}",
                )
            )
            reported_master_count = True

        if header.layout != "fixed":
            continue
        signals = (child.n_sig, tuple(child.sig_name or []))
        if reference_signals is None:
            reference_signals = signals
        elif signals != reference_signals:
            issues.append(
                source.issue(
                    segment,
                    "fixed_layout",
                    "Signal count or names differ from the first segment",
                )
            )


def _check_signals(source, name, header, issues):
    if len(header.file_name or []) != header.n_sig:
        issues.append(
            source.issue(name, "signals", "Signal count does not match header")
        )
        return

    channels = defaultdict(list)
    for index, file_name in enumerate(header.file_name or []):
        if file_name != "~":
            channels[file_name].append(index)

    readable = bool(channels)
    for file_name, indices in sorted(channels.items()):
        try:
            signal_exists = source.exists(file_name)
        except Exception as exc:
            issues.append(
                source.issue(
                    name,
                    "signal_unavailable",
                    f"Referenced signal file could not be read: {exc}",
                    file_name,
                )
            )
            readable = False
            continue
        if not signal_exists:
            code = (
                "missing_signal"
                if source.missing_is_definite()
                else "signal_unavailable"
            )
            issues.append(
                source.issue(
                    name,
                    code,
                    source.missing_message("Referenced signal file"),
                    file_name,
                )
            )
            readable = False
            continue
        if source.is_symlink(file_name):
            issues.append(
                source.issue(
                    name, "symlink", "Signal file is a symbolic link", file_name
                )
            )
            readable = False
            continue
        _check_signal_size(source, name, file_name, header, indices, issues)

    if readable and header.sig_len != 0:
        try:
            source.read_first_frame(name)
        except Exception as exc:
            issues.append(source.issue(name, "signal_read", str(exc)))


def _check_signal_size(source, name, file_name, header, indices, issues):
    if header.sig_len is None:
        return
    formats = {header.fmt[index] for index in indices}
    offsets = {(header.byte_offset[index] or 0) for index in indices}
    if len(formats) != 1 or len(offsets) != 1:
        issues.append(
            source.issue(
                name,
                "signal_layout",
                "Channels sharing a file have different formats or byte offsets",
                file_name,
            )
        )
        return
    fmt = formats.pop()
    if fmt in _signal.COMPRESSED_FMTS:
        return  # FLAC size does not give a useful lower bound on sample count.
    try:
        samples_per_frame = sum(header.samps_per_frame[index] or 1 for index in indices)
        required = offsets.pop() + _signal._required_byte_num(
            "read", fmt, header.sig_len * samples_per_frame
        )
    except (IndexError, KeyError, OSError, TypeError, ValueError) as exc:
        issues.append(source.issue(name, "signal_layout", str(exc), file_name))
        return
    try:
        actual = source.file_size(file_name)
    except Exception as exc:
        code = "signal_unavailable" if _is_remote(source.path) else "signal_layout"
        issues.append(source.issue(name, code, str(exc), file_name))
        return
    if actual is None:
        return  # Some remote servers do not report a file size.
    if actual < required:
        issues.append(
            source.issue(
                name,
                "short_signal",
                f"Signal file has {actual} bytes; at least {required} are required",
                file_name,
            )
        )
