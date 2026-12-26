"""Read and write JSON header files.

The JSON encoding holds the same fields as a classic header file. See "JSON
Header Files" in the WFDB specification (https://github.com/wfdb/wfdb-spec).

A JSON header is read into the same structures as a classic header, so nothing
after parsing needs to know which encoding a file uses. To write one, the
classic header lines are converted, so that both encodings are written from the
same checked fields.
"""

import datetime
import json
import math
import re
from collections.abc import Sequence

from wfdb.io import _header
from wfdb.io.header import HeaderSyntaxError, rx_record, rx_segment, rx_signal

# The specification version of the headers that are written, and the major
# version that can be read
_VERSION = "2.0"
_MAJOR_VERSION = 2

_RECORD_KEYS = frozenset(
    (
        "wfdb_version",
        "record_name",
        "sampling_frequency",
        "counter_frequency",
        "base_counter_value",
        "number_of_frames",
        "base_time",
        "base_date",
        "files",
        "number_of_signals",
        "segments",
        "comments",
    )
)
_FILE_KEYS = frozenset(("name", "format", "byte_offset", "block_size", "signals"))
_SIGNAL_KEYS = frozenset(
    (
        "name",
        "samples_per_frame",
        "skew",
        "adc_gain",
        "baseline",
        "units",
        "adc_resolution",
        "adc_zero",
        "initial_value",
        "checksum",
    )
)
_SEGMENT_KEYS = frozenset(("record_name", "length"))

_rx_version = re.compile(r"([0-9]+)\.([0-9]+)")
_rx_time = re.compile(r"([0-9]{2}):([0-9]{2}):([0-9]{2})(?:\.([0-9]+))?")
_rx_date = re.compile(r"[0-9]{4}-[0-9]{2}-[0-9]{2}")
# A file name has no directory and no whitespace. Control characters and ':'
# (which drives and fsspec URIs use) are refused too.
_rx_file_name = re.compile(r"[^/\\:\s\x00-\x1f\x7f-\x9f]+")
_rx_units = re.compile(r"[^\s\x00-\x1f\x7f-\x9f]+")
_rx_control = re.compile(r"[\x00-\x1f\x7f-\x9f]")


def _error(message: str) -> HeaderSyntaxError:
    return HeaderSyntaxError(f"invalid JSON header: {message}")


# Reading


def _unique_object(pairs):
    """Build a JSON object, refusing repeated keys."""
    result = {}
    for key, value in pairs:
        if key in result:
            raise _error(f"the key {key!r} is repeated")
        result[key] = value
    return result


def _refuse_constant(name):
    raise _error(f"{name} is not a JSON number")


def _load(content: str) -> dict:
    """Decode the text of a JSON header file into an object."""
    try:
        data = json.loads(
            content.removeprefix("\ufeff"),
            object_pairs_hook=_unique_object,
            parse_constant=_refuse_constant,
        )
    except HeaderSyntaxError:
        raise
    except (ValueError, RecursionError) as error:
        raise _error(str(error)) from None
    if not isinstance(data, dict):
        raise _error("the header is not an object")
    return data


def _check_object(value, keys, later_minor, where):
    """Check that a value is an object with no null or unknown values."""
    if not isinstance(value, dict):
        raise _error(f"{where} must be an object")
    for key, item in value.items():
        if key not in keys:
            # A later minor version may add keys, which are ignored
            if not later_minor:
                raise _error(f"unknown key {key!r} in {where}")
        elif item is None:
            raise _error(f"{key!r} in {where} must not be null; leave it out")
    return value


def _number(obj, key, where, *, above_zero=False):
    """Return a finite number from an object, or None if it is not given."""
    value = obj.get(key)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise _error(f"{key!r} in {where} must be a number")
    try:
        finite = math.isfinite(value)
    except OverflowError:
        finite = False
    if not finite:
        raise _error(f"{key!r} in {where} is out of range")
    if above_zero and not value > 0:
        raise _error(f"{key!r} in {where} must be greater than zero")
    return float(value)


def _integer(obj, key, where, *, minimum=None, maximum=None):
    """Return an integer from an object, or None if it is not given."""
    value = obj.get(key)
    if value is None:
        return None
    # As in JSON Schema, a number with no fractional part is an integer
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    if isinstance(value, bool) or not isinstance(value, int):
        raise _error(f"{key!r} in {where} must be an integer")
    if (minimum is not None and value < minimum) or (
        maximum is not None and value > maximum
    ):
        raise _error(f"{key!r} in {where} is out of range: {value}")
    return value


def _string(obj, key, where, pattern=None):
    """Return a string from an object, or None if it is not given."""
    value = obj.get(key)
    if value is None:
        return None
    if not isinstance(value, str):
        raise _error(f"{key!r} in {where} must be a string")
    if pattern is not None and not pattern.fullmatch(value):
        raise _error(f"invalid {key!r} in {where}: {value!r}")
    return value


def _array(obj, key, where, *, required=False):
    """Return an array from an object, or None if it is not given."""
    value = obj.get(key)
    if value is None:
        if required:
            raise _error(f"{where} has no {key!r}")
        return None
    if not isinstance(value, list):
        raise _error(f"{key!r} in {where} must be an array")
    return value


def _base_time(data):
    text = _string(data, "base_time", "the header", _rx_time)
    if text is None:
        return None
    hours, minutes, seconds, fraction = _rx_time.fullmatch(text).groups()
    # datetime.time holds microseconds; further digits are dropped
    microseconds = int((fraction or "")[:6].ljust(6, "0"))
    try:
        return datetime.time(int(hours), int(minutes), int(seconds), microseconds)
    except ValueError:
        raise _error(f"invalid 'base_time': {text!r}") from None


def _base_date(data):
    text = _string(data, "base_date", "the header", _rx_date)
    if text is None:
        return None
    try:
        return datetime.date.fromisoformat(text)
    except ValueError:
        raise _error(f"invalid 'base_date': {text!r}") from None


def _signals(files, later_minor):
    """Return the signals of the items of 'files'."""
    signals = []
    names = set()
    for index, item in enumerate(files):
        where = f"files[{index}]"
        _check_object(item, _FILE_KEYS, later_minor, where)
        fmt = _integer(item, "format", where, minimum=0)
        if fmt is None:
            raise _error(f"{where} has no 'format'")
        file_name = _string(item, "name", where, _rx_file_name)
        if fmt == 0:
            if file_name is not None:
                raise _error(f"{where} is in format 0, so it must not have a 'name'")
            # The classic encoding's placeholder for no signal file
            file_name = "~"
        else:
            if file_name is None:
                raise _error(f"{where} has no 'name'")
            if file_name in names:
                raise _error(f"the file {file_name!r} is in more than one item")
            names.add(file_name)
        byte_offset = _integer(item, "byte_offset", where, minimum=0)
        block_size = _integer(item, "block_size", where, minimum=0)
        items = _array(item, "signals", where, required=True)
        if not items:
            raise _error(f"'signals' in {where} is empty")
        for number, signal in enumerate(items):
            signals.append(
                _signal(
                    signal,
                    later_minor,
                    f"{where}.signals[{number}]",
                    file_name=file_name,
                    fmt=str(fmt),
                    byte_offset=byte_offset,
                    block_size=block_size,
                )
            )
    return signals


def _signal(signal, later_minor, where, **file_fields):
    """Return the fields of one signal, with those of its file."""
    _check_object(signal, _SIGNAL_KEYS, later_minor, where)

    name = _string(signal, "name", where)
    if name is not None and (
        not name or name.strip(" ") != name or _rx_control.search(name)
    ):
        raise _error(f"invalid 'name' in {where}: {name!r}")

    gain = _number(signal, "adc_gain", where)
    if gain == 0:
        raise _error(f"'adc_gain' in {where} must not be 0; leave it out")

    fields = dict(file_fields)
    fields.update(
        samps_per_frame=_integer(signal, "samples_per_frame", where, minimum=1),
        skew=_integer(signal, "skew", where, minimum=0),
        adc_gain=200.0 if gain is None else gain,
        baseline=_integer(signal, "baseline", where),
        units=_string(signal, "units", where, _rx_units) or "mV",
        adc_res=_integer(signal, "adc_resolution", where, minimum=1),
        adc_zero=_integer(signal, "adc_zero", where),
        init_value=_integer(signal, "initial_value", where),
        checksum=_integer(signal, "checksum", where, minimum=-32768, maximum=32767),
        sig_name=name,
        uncalibrated=gain is None,
    )
    if fields["samps_per_frame"] is None:
        fields["samps_per_frame"] = 1
    if fields["baseline"] is None:
        fields["baseline"] = fields["adc_zero"] or 0
    return fields


def _fill_placeholders(fields, frames_given):
    """Give a signal the values that a classic header must have.

    The classic encoding cannot leave out a field that comes before a given
    one, so it writes a placeholder or the value when not given. Filling these
    in gives the same header as reading the classic form of the file.
    """
    order = (
        "adc_res",
        "adc_zero",
        "init_value",
        "checksum",
        "block_size",
        "sig_name",
    )
    given = [index for index, key in enumerate(order) if fields[key] is not None]
    if not given:
        return
    for key in order[: given[-1]]:
        if fields[key] is not None:
            continue
        if key == "init_value":
            fields[key] = fields["adc_zero"]
        elif key == "checksum":
            # With a number of frames, a checksum of 0 is a value rather than
            # a placeholder, so an unknown checksum stays unknown
            if not frames_given:
                fields[key] = 0
        else:
            fields[key] = 0


def _parse_json_header(
    content: str,
) -> _header._ParsedSingleSegmentHeader | _header._ParsedMultiSegmentHeader:
    """Parse a JSON header into the same structure as a classic header."""
    data = _load(content)

    version = data.get("wfdb_version")
    match = _rx_version.fullmatch(version) if isinstance(version, str) else None
    if match is None:
        raise _error(f"'wfdb_version' must be a string like {_VERSION!r}")
    if int(match[1]) != _MAJOR_VERSION:
        raise _error(f"unsupported 'wfdb_version': {version!r}")
    later_minor = int(match[2]) > 0
    _check_object(data, _RECORD_KEYS, later_minor, "the header")

    record_name = _string(data, "record_name", "the header", _header._RECORD_NAME)
    if record_name is None:
        raise _error("the header has no 'record_name'")

    fs = _number(data, "sampling_frequency", "the header", above_zero=True)
    if fs is None:
        fs = 250
    elif round(fs, 8) == float(int(fs)):
        fs = int(fs)
    counter_freq = _number(data, "counter_frequency", "the header", above_zero=True)
    base_counter = _number(data, "base_counter_value", "the header")
    sig_len = _integer(data, "number_of_frames", "the header", minimum=0)
    base_time = _base_time(data)
    base_date = _base_date(data)
    if base_date is not None and base_time is None:
        raise _error("'base_date' is given without 'base_time'")
    frames_given = bool(sig_len)
    # The values that a classic header writes before a later field
    if base_counter is not None and counter_freq is None:
        counter_freq = float(fs)
    if base_time is not None and sig_len is None:
        sig_len = 0

    comments = _array(data, "comments", "the header") or []
    if not all(isinstance(c, str) and not set("\r\n") & set(c) for c in comments):
        raise _error("'comments' must be strings with no line breaks")

    n_sig = _integer(data, "number_of_signals", "the header", minimum=0)
    segments = _array(data, "segments", "the header")
    files = _array(data, "files", "the header")

    if segments is None:
        if n_sig is not None:
            raise _error("'number_of_signals' is given without 'segments'")
        signals = _signals(files or [], later_minor)
        for fields in signals:
            _fill_placeholders(fields, frames_given)
        record = _header._ParsedRecordLine(
            record_name,
            None,
            len(signals),
            fs,
            counter_freq,
            base_counter,
            sig_len,
            base_time,
            base_date,
        )
        parsed = tuple(_header._ParsedSignalLine(**fields) for fields in signals)
        return _header._ParsedSingleSegmentHeader(
            record, parsed or None, tuple(comments)
        )

    if files is not None:
        raise _error("a header cannot have both 'files' and 'segments'")
    if not segments:
        raise _error("'segments' is empty")
    if n_sig is None or "number_of_frames" not in data:
        raise _error(
            "a header with 'segments' needs 'number_of_signals' and 'number_of_frames'"
        )
    lines = []
    for index, segment in enumerate(segments):
        where = f"segments[{index}]"
        _check_object(segment, _SEGMENT_KEYS, later_minor, where)
        name = _string(segment, "record_name", where, _header._RECORD_NAME)
        length = _integer(segment, "length", where, minimum=0)
        if length is None:
            raise _error(f"{where} has no 'length'")
        lines.append(_header._ParsedSegmentLine(name or "~", length))
    record = _header._ParsedRecordLine(
        record_name,
        len(lines),
        n_sig,
        fs,
        counter_freq,
        base_counter,
        sig_len,
        base_time,
        base_date,
    )
    return _header._ParsedMultiSegmentHeader(record, tuple(lines), tuple(comments))


# Writing


def _json_number(value: float) -> int | float:
    """Write a whole number without a decimal point."""
    value = float(value)
    return int(value) if value.is_integer() and abs(value) < 2**53 else value


def _record_values(record_line: str) -> tuple[dict, bool]:
    """Return the JSON keys of a record line, and whether it has segments."""
    match = rx_record.fullmatch(record_line)
    if match is None:
        raise HeaderSyntaxError(f"invalid syntax in record line: {record_line!r}")
    given = match.groupdict()
    fields = _header._parse_record_line(record_line)
    out = {"wfdb_version": _VERSION, "record_name": fields["record_name"]}
    if given["fs"]:
        out["sampling_frequency"] = _json_number(fields["fs"])
    if fields["counter_freq"] is not None:
        out["counter_frequency"] = _json_number(fields["counter_freq"])
    if fields["base_counter"] is not None:
        out["base_counter_value"] = _json_number(fields["base_counter"])
    # A number of frames of 0 means that it is not given
    if fields["sig_len"]:
        out["number_of_frames"] = fields["sig_len"]
    time = fields["base_time"]
    if time is not None:
        text = time.strftime("%H:%M:%S")
        if time.microsecond:
            text += f".{time.microsecond:06d}".rstrip("0")
        out["base_time"] = text
        if fields["base_date"] is not None:
            out["base_date"] = fields["base_date"].isoformat()
    if fields["n_seg"] is None:
        return out, False
    out["number_of_frames"] = fields["sig_len"] or 0
    out["number_of_signals"] = fields["n_sig"]
    return out, True


def _file_items(
    signal_lines: Sequence[str],
    frames_given: bool,
    unknown_checksums: Sequence[int] = (),
) -> list[dict]:
    """Return the items of 'files' for the signal lines of a classic header."""
    files = []
    previous = None
    for channel, line in enumerate(signal_lines):
        match = rx_signal.fullmatch(line)
        if match is None:
            raise HeaderSyntaxError(f"invalid syntax in signal line: {line!r}")
        given = match.groupdict(default="")
        fmt = int(given["fmt"])
        item = {} if fmt == 0 else {"name": given["file_name"]}
        item["format"] = fmt
        for key in ("byte_offset", "block_size"):
            if given[key]:
                item[key] = int(given[key])
        # Consecutive signal lines with the same file become one item
        shared = (
            item.get("name"),
            fmt,
            item.get("byte_offset", 0),
            item.get("block_size", 0),
        )
        if shared != previous:
            previous = shared
            files.append({**item, "signals": []})

        signal = {}
        name = given["sig_name"].strip()
        if name:
            signal["name"] = name
        if given["samps_per_frame"]:
            signal["samples_per_frame"] = int(given["samps_per_frame"])
        if given["skew"]:
            signal["skew"] = int(given["skew"])
        # A gain of 0 means that the signal is uncalibrated
        if given["adc_gain"] and float(given["adc_gain"]) != 0:
            signal["adc_gain"] = _json_number(float(given["adc_gain"]))
        if given["baseline"]:
            signal["baseline"] = int(given["baseline"])
        units = given["units"].removeprefix("/")
        if units:
            signal["units"] = units
        # An ADC resolution of 0 means that it is unknown
        if given["adc_res"] and int(given["adc_res"]) != 0:
            signal["adc_resolution"] = int(given["adc_res"])
        if given["adc_zero"]:
            signal["adc_zero"] = int(given["adc_zero"])
        if given["init_value"]:
            signal["initial_value"] = int(given["init_value"])
        # Without a number of frames, a checksum of 0 is a placeholder
        known = channel not in unknown_checksums
        if known and given["checksum"] and (frames_given or int(given["checksum"])):
            signal["checksum"] = (int(given["checksum"]) + 32768) % 65536 - 32768
        files[-1]["signals"].append(signal)
    return files


def _json_header_text(
    header_lines: Sequence[str], unknown_checksums: Sequence[int] = ()
) -> str:
    """Convert the lines of a classic header to the text of a JSON header.

    Parameters
    ----------
    header_lines : sequence of str
        The record line, the signal or segment lines, and the comment lines,
        each of which starts with '#'.
    unknown_checksums : sequence of int, optional
        Channels whose checksum in the lines is only a placeholder. It is left
        out of the JSON header.

    Returns
    -------
    str
        The content of the JSON header file.

    Raises
    ------
    HeaderSyntaxError
        If the header cannot be written as a valid JSON header.

    """
    fields = [line.strip() for line in header_lines if not line.startswith("#")]
    comments = [line[1:] for line in header_lines if line.startswith("#")]
    out, has_segments = _record_values(fields[0])
    if has_segments:
        segments = []
        for line in fields[1:]:
            match = rx_segment.fullmatch(line)
            if match is None:
                raise HeaderSyntaxError(f"invalid syntax in segment line: {line!r}")
            name = match["seg_name"]
            segment = {} if name == "~" else {"record_name": name}
            segments.append({**segment, "length": int(match["seg_len"])})
        out["segments"] = segments
    elif fields[1:]:
        out["files"] = _file_items(
            fields[1:], "number_of_frames" in out, unknown_checksums
        )
    if comments:
        out["comments"] = comments
    text = json.dumps(out, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    # Refuse to write a header that could not be read back
    _parse_json_header(text)
    return text
