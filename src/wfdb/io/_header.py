import datetime
import math
import re
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from wfdb.io import _signal, util
from wfdb.io._deprecation import deprecated_internal_method
from wfdb.io.header import (
    HeaderSyntaxError,
    _is_json_header,
    parse_header_content,
    rx_record,
    rx_segment,
    rx_signal,
)

"""
Notes
-----
In the original WFDB package, certain fields have default values, but
not all of them. Some attributes need to be present for core
functionality, i.e. baseline, whereas others are not essential, yet have
defaults, i.e. base_time.

This inconsistency has likely resulted in the generation of incorrect
files, and general confusion. This library aims to make explicit,
whether certain fields are present in the file, by setting their values
to None if they are not written in, unless the fields are essential, in
which case an actual default value will be set.

The read vs write default values are different for 2 reasons:
1. We want to force the user to be explicit with certain important
   fields when writing WFDB records fields, without affecting
   existing WFDB headers when reading.
2. Certain unimportant fields may be dependencies of other
   important fields. When writing, we want to fill in defaults
   so that the user doesn't need to. But when reading, it should
   be clear that the fields are missing.

"""
int_types = (int, np.integer)
float_types = (float, np.floating) + int_types

_SPECIFICATION_COLUMNS = [
    "allowed_types",
    "delimiter",
    "dependency",
    "write_required",
    "read_default",
    "write_default",
]

RECORD_SPECS = pd.DataFrame(
    index=[
        "record_name",
        "n_seg",
        "n_sig",
        "fs",
        "counter_freq",
        "base_counter",
        "sig_len",
        "base_time",
        "base_date",
    ],
    columns=_SPECIFICATION_COLUMNS,
    dtype="object",
    data=[
        [(str,), "", None, True, None, None],  # record_name
        [int_types, "/", "record_name", True, None, None],  # n_seg
        [int_types, " ", "record_name", True, None, None],  # n_sig
        [float_types, " ", "n_sig", True, 250, None],  # fs
        [float_types, "/", "fs", False, None, None],  # counter_freq
        [float_types, "(", "counter_freq", False, None, None],  # base_counter
        [int_types, " ", "fs", True, None, None],  # sig_len
        [
            (datetime.time,),
            " ",
            "sig_len",
            False,
            None,
            "00:00:00",
        ],  # base_time
        [(datetime.date,), " ", "base_time", False, None, None],  # base_date
    ],
)

# A record name, as the WFDB specification defines it. Segment names and the
# record names of annotation files follow the same rule.
_RECORD_NAME = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_-]{0,49}")
_RECORD_NAME_RULE = (
    "must be 1 to 50 ASCII letters, digits, underscores or hyphens, "
    "and must not start with a hyphen"
)


SIGNAL_SPECS = pd.DataFrame(
    index=[
        "file_name",
        "fmt",
        "samps_per_frame",
        "skew",
        "byte_offset",
        "adc_gain",
        "baseline",
        "units",
        "adc_res",
        "adc_zero",
        "init_value",
        "checksum",
        "block_size",
        "sig_name",
    ],
    columns=_SPECIFICATION_COLUMNS,
    dtype="object",
    data=[
        [(str,), "", None, True, None, None],  # file_name
        [(str,), " ", "file_name", True, None, None],  # fmt
        [int_types, "x", "fmt", False, 1, None],  # samps_per_frame
        [int_types, ":", "fmt", False, None, None],  # skew
        [int_types, "+", "fmt", False, None, None],  # byte_offset
        [float_types, " ", "fmt", True, 200.0, None],  # adc_gain
        [int_types, "(", "adc_gain", True, 0, None],  # baseline
        [(str,), "/", "adc_gain", True, "mV", None],  # units
        [int_types, " ", "adc_gain", False, None, 0],  # adc_res
        [int_types, " ", "adc_res", False, None, 0],  # adc_zero
        [int_types, " ", "adc_zero", False, None, None],  # init_value
        [int_types, " ", "init_value", False, None, None],  # checksum
        [int_types, " ", "checksum", False, None, 0],  # block_size
        [(str,), " ", "block_size", False, None, None],  # sig_name
    ],
)

SEGMENT_SPECS = pd.DataFrame(
    index=["seg_name", "seg_len"],
    columns=_SPECIFICATION_COLUMNS,
    dtype="object",
    data=[
        [(str,), "", None, True, None, None],  # seg_name
        [int_types, " ", "seg_name", True, None, None],  # seg_len
    ],
)

# Specifications of all WFDB header fields, except for comments
FIELD_SPECS = pd.concat((RECORD_SPECS, SIGNAL_SPECS, SEGMENT_SPECS))

# The same specifications as dictionaries, for code that runs once per field of
# every signal or segment, where DataFrame lookups dominate the run time.
_RECORD_SPECS = RECORD_SPECS.to_dict("index")
_SIGNAL_SPECS = SIGNAL_SPECS.to_dict("index")
_SEGMENT_SPECS = SEGMENT_SPECS.to_dict("index")

_AUTO_FILE_NAME = object()


def _single_segment_write_default(field, current, n_sig, formats, snapshot=None):
    """Resolve one missing header field from explicit values and channel data."""
    if field in _RECORD_SPECS:
        default = _RECORD_SPECS[field]["write_default"]
        return default if current is None else None
    if field not in _SIGNAL_SPECS:
        return None

    present = (
        current is not None if snapshot is None else field in snapshot.present_fields
    )
    if field == "file_name" and not present:
        return _AUTO_FILE_NAME
    default = _SIGNAL_SPECS[field]["write_default"]
    if default is None or present:
        return None
    if field == "adc_res":
        if snapshot is not None:
            formats = (
                [channel.fmt for channel in snapshot.channels]
                if "fmt" in snapshot.present_fields
                else None
            )
        if formats is not None:
            return _signal._fmt_res(formats)
    count = snapshot.n_channels if snapshot is not None else n_sig
    return [default] * count


@dataclass(frozen=True)
class _ParsedSignalLine:
    """Fields from one signal line, parsed or captured from a Record."""

    file_name: str | None
    fmt: str | None
    samps_per_frame: int | None
    skew: int | None
    byte_offset: int | None
    adc_gain: float | None
    baseline: int | None
    units: str | None
    adc_res: int | None
    adc_zero: int | None
    init_value: int | None
    checksum: int | None
    block_size: int | None
    sig_name: str | None
    uncalibrated: bool = False


@dataclass(frozen=True)
class _SignalStorageFields:
    """Declared storage fields for one channel in a current Record view.

    These are copied from mutable Record attributes. They are not necessarily
    the bytes that a future write will produce: a writer may rename files,
    clear offsets, or omit skew that has already been applied to loaded values.
    """

    file_name: str | None
    fmt: str | None
    samps_per_frame: int | None
    skew: int | None
    byte_offset: int | None
    adc_res: int | None
    adc_zero: int | None
    init_value: int | None
    checksum: int | None
    block_size: int | None


@dataclass(frozen=True)
class _SignalFieldSnapshot:
    """One immutable view of aligned per-channel Record fields."""

    n_channels: int
    channels: tuple[_ParsedSignalLine, ...]
    present_fields: frozenset[str]

    @property
    def storage(self) -> tuple[_SignalStorageFields, ...]:
        """Group each channel's current storage declarations."""
        return tuple(
            _SignalStorageFields(
                file_name=channel.file_name,
                fmt=channel.fmt,
                samps_per_frame=channel.samps_per_frame,
                skew=channel.skew,
                byte_offset=channel.byte_offset,
                adc_res=channel.adc_res,
                adc_zero=channel.adc_zero,
                init_value=channel.init_value,
                checksum=channel.checksum,
                block_size=channel.block_size,
            )
            for channel in self.channels
        )


def _format_record_header_value(field: str, value: object) -> str:
    """Format one explicit record field for a WFDB header line."""
    text = str(value)
    if field == "fs" and isinstance(value, float):
        if round(value, 8) == float(int(value)):
            text = str(int(value))
    elif field == "base_time" and "." in text:
        text = text.rstrip("0")
    elif field == "base_date":
        text = value.strftime("%d/%m/%Y")
    return text


def _record_header_line(
    fields: Mapping[str, object], included: Sequence[str], *, close_counter: bool
) -> str:
    """Serialize the record line from explicit values and selected fields."""
    line = ""
    for field in _RECORD_SPECS:
        if field in included:
            line += _RECORD_SPECS[field]["delimiter"]
            line += _format_record_header_value(field, fields[field])
            if close_counter and field == "base_counter":
                line += ")"
    return line


def _serialize_single_header_lines(
    record_fields: Mapping[str, object],
    channels: Sequence[_ParsedSignalLine],
    record_write_fields: Sequence[str],
    signal_write_fields: Mapping[str, Sequence[int]],
) -> list[str]:
    """Serialize a single-segment header without reading a Record object."""
    lines = [
        _record_header_line(record_fields, record_write_fields, close_counter=True)
    ]
    for channel_index, channel in enumerate(channels):
        line = ""
        for field in _SIGNAL_SPECS:
            if (
                field in signal_write_fields
                and channel_index in signal_write_fields[field]
            ):
                line += _SIGNAL_SPECS[field]["delimiter"]
                value = getattr(channel, field)
                if field == "checksum":
                    # The specification gives checksums as signed 16-bit
                    # integers; readers compare them modulo 65536
                    value = (int(value) + 32768) % 65536 - 32768
                line += str(value)
            if field == "baseline":
                line += ")"
        lines.append(line)
    if "comments" in record_write_fields:
        lines.extend("#" + comment for comment in record_fields["comments"])
    return lines


def _serialize_multi_header_lines(
    record_fields: Mapping[str, object],
    segments: Sequence[tuple[str, int]],
    write_fields: Sequence[str],
) -> list[str]:
    """Serialize a multi-segment header without reading a MultiRecord."""
    lines = [_record_header_line(record_fields, write_fields, close_counter=True)]
    for name, length in segments:
        lines.append(
            _SEGMENT_SPECS["seg_name"]["delimiter"]
            + str(name)
            + _SEGMENT_SPECS["seg_len"]["delimiter"]
            + str(length)
        )
    if "comments" in write_fields:
        lines.extend("#" + comment for comment in record_fields["comments"])
    return lines


def _select_record_header_fields(
    record_fields: Mapping[str, object], *, multi_segment: bool
) -> list[str]:
    """Choose record-line fields from one captured set of values."""
    specs = dict(_RECORD_SPECS)
    if not multi_segment:
        del specs["n_seg"]
    selected = []
    for field in reversed(specs):
        if field in selected:
            continue
        if specs[field]["write_required"] or record_fields[field] is not None:
            required = field
            while required is not None:
                selected.append(required)
                required = specs[required]["dependency"]
    if record_fields["comments"] is not None:
        selected.append("comments")
    return selected


def _select_signal_header_fields(
    channels: Sequence[_ParsedSignalLine],
) -> dict[str, list[int]]:
    """Choose signal-line fields from captured per-channel values."""
    selected_by_channel = []
    for channel in channels:
        selected = []
        for field in reversed(_SIGNAL_SPECS):
            if field in selected:
                continue
            if _SIGNAL_SPECS[field]["write_required"] or (
                getattr(channel, field) is not None
            ):
                required = field
                while required is not None:
                    selected.append(required)
                    required = _SIGNAL_SPECS[required]["dependency"]
        selected_by_channel.append(selected)
    return {
        field: [
            index
            for index, selected in enumerate(selected_by_channel)
            if field in selected
        ]
        for field in SIGNAL_SPECS.index
        if any(field in selected for selected in selected_by_channel)
    }


def _capture_signal_fields(
    record, fields, n_channels: int | None = None
) -> _SignalFieldSnapshot:
    """Capture aligned parallel fields as signal-line objects."""
    if n_channels is None:
        n_channels = record.n_sig
    field_names = tuple(fields)
    present = frozenset(
        name for name in field_names if getattr(record, name) is not None
    )
    for name in field_names:
        if name not in present:
            continue
        values = getattr(record, name)
        if isinstance(values, (str, bytes)):
            aligned = False
        else:
            try:
                aligned = len(values) == n_channels
            except TypeError:
                aligned = False
        if not aligned:
            raise ValueError(f"{name} must have {n_channels} channel entries")
    channels = tuple(
        _ParsedSignalLine(
            **{
                name: getattr(record, name)[channel] if name in present else None
                for name in SIGNAL_SPECS.index
            }
        )
        for channel in range(n_channels)
    )
    return _SignalFieldSnapshot(n_channels, channels, present)


def _capture_write_signal_fields(record, fields) -> _SignalFieldSnapshot:
    """Capture channel fields after checking the writer's list contract."""
    for field in fields:
        value = getattr(record, field)
        if value is not None and not isinstance(value, list):
            raise TypeError(f"Field `{field}` must be a list.")
    return _capture_signal_fields(record, fields)


def _capture_write_signal_fields_from_values(
    values: Mapping[str, object], n_channels: int, fields
) -> _SignalFieldSnapshot:
    """Capture write channels from explicit parallel field values."""
    field_names = tuple(fields)
    for field in field_names:
        value = values[field]
        if value is not None and not isinstance(value, list):
            raise TypeError(f"Field `{field}` must be a list.")
    present = frozenset(field for field in field_names if values[field] is not None)
    for field in field_names:
        if field in present and len(values[field]) != n_channels:
            raise ValueError(f"{field} must have {n_channels} channel entries")
    channels = tuple(
        _ParsedSignalLine(
            **{
                field: values[field][channel] if field in present else None
                for field in SIGNAL_SPECS.index
            }
        )
        for channel in range(n_channels)
    )
    return _SignalFieldSnapshot(n_channels, channels, present)


@dataclass(frozen=True)
class _ParsedSegmentLine:
    """Fields from one segment line in a multi-segment header."""

    seg_name: str
    seg_len: int


@dataclass(frozen=True)
class _ParsedRecordLine:
    """Fields from the record line shared by both header forms."""

    record_name: str
    n_seg: int | None
    n_sig: int
    fs: float | int
    counter_freq: float | None
    base_counter: float | None
    sig_len: int | None
    base_time: datetime.time | None
    base_date: datetime.date | None


@dataclass(frozen=True)
class _ParsedSingleSegmentHeader:
    """Fields parsed from a header containing signal lines."""

    record_fields: _ParsedRecordLine
    signals: tuple[_ParsedSignalLine, ...] | None
    comments: tuple[str, ...]


@dataclass(frozen=True)
class _ParsedMultiSegmentHeader:
    """Fields parsed from a header containing segment lines."""

    record_fields: _ParsedRecordLine
    segments: tuple[_ParsedSegmentLine, ...]
    comments: tuple[str, ...]


def _auto_signal_file_names(
    record_name, n_sig, formats, samps_per_frame, snapshot=None
):
    """Choose signal file names from explicit channel fields."""
    if snapshot is None:
        fmt = formats or [None] * n_sig
        spf = samps_per_frame or [None] * n_sig
        n_channels = n_sig
    else:
        fmt = [channel.fmt for channel in snapshot.channels]
        spf = [channel.samps_per_frame for channel in snapshot.channels]
        n_channels = snapshot.n_channels
    num_groups = 0
    group_number = []
    prev_fmt = prev_spf = None
    channels_in_group = 0

    for ch_fmt, ch_spf in zip(fmt, spf):
        if ch_fmt != prev_fmt:
            num_groups += 1
            channels_in_group = 0
        elif ch_fmt in ("508", "516", "524"):
            if channels_in_group >= 8 or ch_spf != prev_spf:
                num_groups += 1
                channels_in_group = 0
        group_number.append(num_groups)
        channels_in_group += 1
        prev_fmt = ch_fmt
        prev_spf = ch_spf

    if num_groups < 2:
        return [record_name + ".dat"] * n_channels
    digits = len(str(group_number[-1]))
    return [
        record_name + "_" + str(group).rjust(digits, "0") + ".dat"
        for group in group_number
    ]


def _single_segment_write_fields(record_fields, n_sig, snapshot, check_n_sig):
    """Select write fields from explicit record and channel values."""
    selected_record = _select_record_header_fields(record_fields, multi_segment=False)
    if record_fields["comments"] is not None:
        # Preserve the existing get_write_fields result until encoder cleanup.
        selected_record.append("comments")
    check_n_sig("n_sig")
    selected_signal = (
        _select_signal_header_fields(snapshot.channels) if n_sig > 0 else None
    )
    return selected_record, selected_signal


def _check_signal_snapshot_cohesion(snapshot: _SignalFieldSnapshot) -> None:
    """Check that channels sharing a signal file agree on format and offset."""
    if snapshot.n_channels == 0:
        return
    storage = snapshot.storage
    file_names = [channel.file_name for channel in storage]
    formats = [channel.fmt for channel in storage]
    offsets = [channel.byte_offset for channel in storage]

    datfmts = {}
    for channel in range(snapshot.n_channels):
        if file_names[channel] not in datfmts:
            datfmts[file_names[channel]] = formats[channel]
        elif datfmts[file_names[channel]] != formats[channel]:
            raise ValueError(
                "Each file_name (dat file) specified must have the same fmt"
            )

    datoffsets = {}
    if offsets is not None:
        for channel in range(snapshot.n_channels):
            if offsets[channel] is None:
                continue
            if file_names[channel] not in datoffsets:
                datoffsets[file_names[channel]] = offsets[channel]
            elif datoffsets[file_names[channel]] != offsets[channel]:
                raise ValueError(
                    "Each file_name (dat file) specified must have the same byte offset"
                )


_HEADER_ENCODINGS = ("classic", "json")


def _check_header_encoding(header_encoding):
    """Refuse an unknown header encoding, before anything is written."""
    if header_encoding not in _HEADER_ENCODINGS:
        raise ValueError(
            f"header_encoding must be 'classic' or 'json', not {header_encoding!r}"
        )


def _write_header_lines(
    record_name,
    header_lines,
    write_dir,
    wfdb_archive,
    header_encoding="classic",
    unknown_checksums=(),
):
    """Write explicit header lines to a folder or open archive.

    The lines are those of a classic header. With ``header_encoding="json"``
    they are converted, and the file is written in JSON, without the checksums
    of the channels in ``unknown_checksums``.

    """
    _check_header_encoding(header_encoding)
    if header_encoding == "json":
        # Imported here because the module uses the structures defined above
        from wfdb.io._json_header import _json_header_text

        text = _json_header_text(header_lines, unknown_checksums)
        header_lines = text.rstrip("\n").split("\n")
    file_name = record_name + ".hea"
    if wfdb_archive is not None:
        content = "".join(f"{line}\n" for line in header_lines)
        wfdb_archive.write(file_name, content.encode("utf-8"))
    else:
        util.lines_to_file(file_name, write_dir, header_lines)


def _write_checked_single_header(
    header_fields,
    expanded,
    validate_field,
    write_dir,
    wfdb_archive,
    header_encoding="classic",
    fill_checksums=False,
    computed_checksums=None,
) -> _SignalFieldSnapshot:
    """Validate and write a single-segment header from explicit fields.

    With ``fill_checksums``, a checksum of None that a later field needs is
    taken from ``computed_checksums`` if given, and is otherwise written as 0
    in a classic header and left out of a JSON header.

    """
    validate_field("n_sig")
    fields = (
        SIGNAL_SPECS.index if expanded else SIGNAL_SPECS.index.drop("samps_per_frame")
    )
    snapshot = _capture_write_signal_fields_from_values(
        header_fields, header_fields["n_sig"], fields
    )
    rec_write_fields = _select_record_header_fields(header_fields, multi_segment=False)
    if header_fields["comments"] is not None:
        # Keep the legacy field list until the legacy path is removed.
        rec_write_fields.append("comments")
    sig_write_fields = (
        _select_signal_header_fields(snapshot.channels)
        if snapshot.n_channels > 0
        else None
    )
    if not expanded:
        sig_write_fields.pop("samps_per_frame", None)

    # Derived initial values and checksums make these positional fields
    # necessary even when the source header omitted them. Fill only the
    # channels whose outgoing signal lines require the fields, leaving the
    # writer's public attributes untouched.
    filled = False
    for field in ("adc_res", "adc_zero"):
        required = sig_write_fields.get(field, ())
        current = header_fields[field]
        if not required or (
            current is not None
            and (
                not isinstance(current, (list, tuple))
                or len(current) != snapshot.n_channels
            )
        ):
            continue
        values = [None] * snapshot.n_channels if current is None else list(current)
        changed = False
        for channel in required:
            if values[channel] is not None:
                continue
            if field == "adc_res":
                fmt = snapshot.channels[channel].fmt
                if fmt not in _signal.BIT_RES:
                    continue
                values[channel] = _signal._fmt_res(fmt)
            else:
                values[channel] = 0
            changed = True
        if changed:
            header_fields[field] = values
            filled = True

    # A later field of a signal line, such as the description, needs a checksum
    # before it. Use the checksum of the samples if they are known, as the
    # specification says, and otherwise 0, which a classic header then holds
    # for a checksum that is not known.
    unknown_checksums = []
    checksums = header_fields["checksum"]
    if (
        fill_checksums
        and isinstance(checksums, (list, tuple))
        and len(checksums) == snapshot.n_channels
    ):
        missing = [
            channel
            for channel in sig_write_fields.get("checksum", ())
            if checksums[channel] is None
        ]
        if missing:
            known = (
                computed_checksums is not None
                and len(computed_checksums) == snapshot.n_channels
            )
            filled_checksums = list(checksums)
            for channel in missing:
                if known:
                    filled_checksums[channel] = int(computed_checksums[channel])
                else:
                    filled_checksums[channel] = 0
                    unknown_checksums.append(channel)
            header_fields["checksum"] = filled_checksums
            filled = True

    if filled:
        snapshot = _capture_write_signal_fields_from_values(
            header_fields, header_fields["n_sig"], fields
        )
        sig_write_fields = _select_signal_header_fields(snapshot.channels)
        if not expanded:
            sig_write_fields.pop("samps_per_frame", None)

    for field in rec_write_fields:
        validate_field(field)
    for field, required_channels in sig_write_fields.items():
        validate_field(
            field,
            required_channels=required_channels,
            signal_snapshot=snapshot,
        )
    _check_signal_snapshot_cohesion(snapshot)
    lines = _serialize_single_header_lines(
        header_fields,
        snapshot.channels,
        rec_write_fields,
        sig_write_fields,
    )
    _write_header_lines(
        header_fields["record_name"],
        lines,
        write_dir,
        wfdb_archive,
        header_encoding,
        unknown_checksums,
    )
    return snapshot


class BaseHeaderMixin:
    """Mixin class with multi-segment header methods.

    Inherited by Record and MultiRecord classes.

    Attributes
    ----------
    N/A

    """

    def _get_write_subset(self, spec_type, signal_snapshot=None):
        """Get the fields used to write a 'record' or 'signal' header.

        Helper function for `get_write_fields`. Gets the default required fields, the
        user defined fields, and their dependencies.

        Parameters
        ----------
        spec_type : str
            The set of specification fields desired. Either 'record' or
            'signal'.
        signal_snapshot : _SignalFieldSnapshot, optional
            Current channel fields to use for signal-field selection.

        Returns
        -------
        write_fields : list or dict
            For record fields,  returns a list of all fields needed. For
            signal fields, it returns a dictionary of all fields needed,
            with keys = field and value = list of channels that must be
            present for the field.

        """
        if spec_type == "record":
            write_fields = []
            record_specs = dict(_RECORD_SPECS)

            # Remove the n_seg requirement for single segment items
            if not hasattr(self, "n_seg"):
                del record_specs["n_seg"]

            for field in reversed(record_specs):
                # Continue if the field has already been included
                if field in write_fields:
                    continue
                # If the field is required by default or has been
                # defined by the user
                if (
                    record_specs[field]["write_required"]
                    or getattr(self, field) is not None
                ):
                    req_field = field
                    # Add the field and its recursive dependencies
                    while req_field is not None:
                        write_fields.append(req_field)
                        req_field = record_specs[req_field]["dependency"]
            # Add comments if any
            if self.comments is not None:
                write_fields.append("comments")

        # signal spec field. Need to return a potentially different list for each
        # channel.
        elif spec_type == "signal":
            # List of lists for each channel
            write_fields = []

            channels = signal_snapshot.channels if signal_snapshot is not None else None
            n_channels = len(channels) if channels is not None else self.n_sig
            for ch in range(n_channels):
                # The fields needed for this channel
                write_fields_ch = []
                for field in reversed(_SIGNAL_SPECS):
                    if field in write_fields_ch:
                        continue

                    if channels is not None:
                        has_value = getattr(channels[ch], field) is not None
                    else:
                        item = getattr(self, field)
                        has_value = item is not None and item[ch] is not None
                    # If the field is required by default or has been defined by the
                    # user
                    if _SIGNAL_SPECS[field]["write_required"] or has_value:
                        req_field = field
                        # Add the field and its recursive dependencies
                        while req_field is not None:
                            write_fields_ch.append(req_field)
                            req_field = _SIGNAL_SPECS[req_field]["dependency"]

                write_fields.append(write_fields_ch)

            # Convert the list of lists to a single dictionary.
            # keys = field and value = list of channels in which the
            # field is required.
            dict_write_fields = {}
            present_fields = {
                field for channel_fields in write_fields for field in channel_fields
            }

            # Check fields in specification order, independently of hash seed.
            for field in _SIGNAL_SPECS:
                if field not in present_fields:
                    continue
                dict_write_fields[field] = []

                for ch in range(n_channels):
                    if field in write_fields[ch]:
                        dict_write_fields[field].append(ch)

            write_fields = dict_write_fields

        return write_fields

    def _preprocess_header(self, field):
        """Get and process the fields as needed before writing"""
        original_field = getattr(self, field)
        string_field = str(original_field)

        # Certain fields need extra processing
        if field == "fs" and isinstance(self.fs, float):
            if round(self.fs, 8) == float(int(self.fs)):
                string_field = str(int(self.fs))
        elif field == "base_time" and "." in string_field:
            string_field = string_field.rstrip("0")
        elif field == "base_date":
            string_field = original_field.strftime("%d/%m/%Y")

        return string_field

    def _write_header_lines(
        self, header_lines, write_dir, wfdb_archive, header_encoding="classic"
    ):
        """Write the lines of this record's header file.

        The file is written to `write_dir`, or into an open .wfdb archive.

        Parameters
        ----------
        header_lines : list
            The lines of the header file.
        write_dir : str
            The directory in which to write the header file.
        wfdb_archive : WFDBArchive or None
            The archive to write the header file to, instead of
            `write_dir`.
        header_encoding : {"classic", "json"}, optional
            The encoding of the header file.

        Returns
        -------
        N/A

        """
        _write_header_lines(
            self.record_name, header_lines, write_dir, wfdb_archive, header_encoding
        )

    get_write_subset = deprecated_internal_method(_get_write_subset)
    preprocess_header = deprecated_internal_method(_preprocess_header)


class HeaderMixin(BaseHeaderMixin):
    """Mixin class with single-segment header methods. Inherited by Record class.

    Attributes
    ----------
    N/A

    """

    def set_defaults(self):
        """Set defaults for fields needed to write the header if they have defaults.

        Parameters
        ----------
        N/A

        Returns
        -------
        N/A

        Notes
        -----
        - This is NOT called by `rdheader`. It is only automatically
          called by the gateway `wrsamp` for convenience.
        - This is also not called by `wrheader` since it is supposed to
          be an explicit function.
        - This is not responsible for initializing the attributes. That
          is done by the constructor.

        See also `set_p_features` and `set_d_features`.

        """
        self.check_field("n_sig")
        snapshot = _capture_write_signal_fields(self, SIGNAL_SPECS.index)
        rfields, sfields = self._get_write_fields(snapshot)
        for f in rfields:
            self._set_default(f)
        for f in sfields:
            self._set_default(f, signal_snapshot=snapshot)

    def wrheader(
        self,
        write_dir="",
        expanded=True,
        wfdb_archive=None,
        header_encoding="classic",
    ):
        """Write a WFDB header file.

        The signals are not used. Before writing:

        - Get the fields used to write the header for this instance.
        - Check each required field.
        - Check that the fields are cohesive with one another.

        Parameters
        ----------
        write_dir : str, optional
            The output directory in which the header is written.
        expanded : bool, optional
            Whether the header file should include `samps_per_frame` (this
            should only be true if the signal files are written using
            `expanded=True`).
        wfdb_archive : WFDBArchive, optional
            An open .wfdb archive to write the header file to, instead of
            `write_dir`.
        header_encoding : {"classic", "json"}, optional
            The encoding of the header file. JSON headers hold the same fields,
            but cannot be read by versions of WFDB software that predate them.

        Returns
        -------
        N/A

        Notes
        -----
        This function does NOT call `set_defaults`. Essential fields
        must be set beforehand.

        A checksum of None, meaning unknown, is needed if a later field of its
        signal line is given. It is then computed from `d_signal` (or
        `e_d_signal` if `expanded`), if the record holds the samples, and
        otherwise written as 0 in a classic header and left out of a JSON
        header.

        """
        self._write_checked_header(
            write_dir, expanded, wfdb_archive, header_encoding, fill_checksums=True
        )

    def _write_checked_header(
        self,
        write_dir,
        expanded,
        wfdb_archive,
        header_encoding="classic",
        fill_checksums=False,
    ):
        """Validate and write a header from one explicit field snapshot."""
        computed_checksums = None
        if fill_checksums:
            samples = getattr(self, "e_d_signal" if expanded else "d_signal", None)
            if samples is not None and hasattr(self, "calc_checksum"):
                computed_checksums = self.calc_checksum(expanded)
        header_fields = {
            field: getattr(self, field, None)
            for field in (*RECORD_SPECS.index, *SIGNAL_SPECS.index)
        }
        header_fields["comments"] = self.comments

        def validate(field, required_channels="all", signal_snapshot=None):
            self.check_field(
                field,
                required_channels,
                signal_snapshot=signal_snapshot,
                header_fields=header_fields,
            )

        return _write_checked_single_header(
            header_fields,
            expanded,
            validate,
            write_dir,
            wfdb_archive,
            header_encoding,
            fill_checksums,
            computed_checksums,
        )

    def _get_write_fields(self, signal_snapshot=None):
        """Get the header fields to write, split into record and signal fields.

        Returns the default required fields, the user defined fields, and their
        dependencies.

        Does NOT include `d_signal` or `e_d_signal`.

        When a channel snapshot is supplied, signal-field selection uses its
        values rather than reading the mutable lists again.

        Parameters
        ----------
        signal_snapshot : _SignalFieldSnapshot, optional
            Current channel fields to use for signal-field selection.

        Returns
        -------
        rec_write_fields : list
            Record specification fields to be written. Includes
            'comment' if present.
        sig_write_fields : dict
            Dictionary of signal specification fields to be written,
            with values equal to the channels that need to be present
            for each field.

        """
        if signal_snapshot is not None:
            record_fields = {
                field: getattr(self, field)
                for field in RECORD_SPECS.index
                if field != "n_seg"
            }
            record_fields["comments"] = self.comments
            return _single_segment_write_fields(
                record_fields, self.n_sig, signal_snapshot, self.check_field
            )

        # Record specification fields
        rec_write_fields = self._get_write_subset("record")

        # Add comments if any
        if self.comments != None:
            rec_write_fields.append("comments")

        # Get required signal fields if signals are present.
        self.check_field("n_sig")

        if self.n_sig > 0:
            sig_write_fields = self._get_write_subset("signal", signal_snapshot)
        else:
            sig_write_fields = None

        return rec_write_fields, sig_write_fields

    def _auto_signal_file_names(self, signal_snapshot=None):
        return _auto_signal_file_names(
            self.record_name,
            self.n_sig,
            self.fmt,
            self.samps_per_frame,
            signal_snapshot,
        )

    def _set_default(self, field, *, signal_snapshot=None):
        """Set a missing attribute to its default value, if it has one.

        Not responsible for initializing the attribute. That is done by the constructor.

        Parameters
        ----------
        field : str
            The desired attribute of the object.
        signal_snapshot : _SignalFieldSnapshot, optional
            Current channel values to use when deriving signal defaults.

        Returns
        -------
        N/A

        """
        if field not in RECORD_SPECS.index and field not in SIGNAL_SPECS.index:
            return
        value = _single_segment_write_default(
            field, getattr(self, field, None), self.n_sig, self.fmt, signal_snapshot
        )
        if value is _AUTO_FILE_NAME:
            value = self._auto_signal_file_names(signal_snapshot)
        if value is not None:
            setattr(self, field, value)

    def _check_field_cohesion(
        self, rec_write_fields, sig_write_fields, signal_snapshot=None
    ):
        """Check the cohesion of fields used to write the header.

        Parameters
        ----------
        rec_write_fields : list
            List of record specification fields to write.
        sig_write_fields : dict
            Dictionary of signal specification fields to write, values
            being equal to a list of channels to write for each field.
        signal_snapshot : _SignalFieldSnapshot, optional
            Current channel fields to use for cohesion checks.

        Returns
        -------
        N/A

        """
        if signal_snapshot is not None:
            _check_signal_snapshot_cohesion(signal_snapshot)
            return
        has_channels = self.n_sig > 0
        if not has_channels:
            return
        for field in sig_write_fields:
            if len(getattr(self, field)) != self.n_sig:
                raise ValueError(
                    "The length of field: " + field + " must match field n_sig."
                )
        datfmts = {}
        for channel in range(self.n_sig):
            name = self.file_name[channel]
            if name not in datfmts:
                datfmts[name] = self.fmt[channel]
            elif datfmts[name] != self.fmt[channel]:
                raise ValueError(
                    "Each file_name (dat file) specified must have the same fmt"
                )

        datoffsets = {}
        if self.byte_offset is not None:
            for channel in range(self.n_sig):
                offset = self.byte_offset[channel]
                if offset is None:
                    continue
                name = self.file_name[channel]
                if name not in datoffsets:
                    datoffsets[name] = offset
                elif datoffsets[name] != offset:
                    raise ValueError(
                        "Each file_name (dat file) specified must have the same byte offset"
                    )

    def _wr_header_file(
        self,
        rec_write_fields,
        sig_write_fields,
        write_dir,
        wfdb_archive=None,
        *,
        signal_snapshot=None,
        record_fields=None,
    ):
        """Write a validated single-segment header from explicit fields."""
        if signal_snapshot is None:
            signal_snapshot = _capture_signal_fields(
                self, SIGNAL_SPECS.index, self.n_sig
            )
        if record_fields is None:
            record_fields = {
                field: getattr(self, field, None) for field in RECORD_SPECS.index
            }
            record_fields["comments"] = self.comments
        lines = _serialize_single_header_lines(
            record_fields,
            signal_snapshot.channels,
            rec_write_fields,
            sig_write_fields,
        )
        self._write_header_lines(lines, write_dir, wfdb_archive)

    get_write_fields = deprecated_internal_method(_get_write_fields)
    set_default = deprecated_internal_method(_set_default)
    check_field_cohesion = deprecated_internal_method(_check_field_cohesion)
    wr_header_file = deprecated_internal_method(_wr_header_file)


class MultiHeaderMixin(BaseHeaderMixin):
    """Mixin class with multi-segment header methods. Inherited by MultiRecord class.

    Attributes
    ----------
    N/A

    """

    n_seg: int
    seg_len: Sequence[int]
    segments: Sequence | None

    def set_defaults(self):
        """Set defaults for fields needed to write the header if they have defaults.

        This is NOT called by rdheader. It is only called by the gateway wrsamp for
        convenience. It is also not called by wrheader since it is supposed to be an
        explicit function. Not responsible for initializing the attributes. That is done
        by the constructor.

        Parameters
        ----------
        N/A

        Returns
        -------
        N/A

        """
        for field in self._get_write_fields():
            self._set_default(field)

    def wrheader(self, write_dir="", wfdb_archive=None, header_encoding="classic"):
        """Write a multi-segment WFDB header file.

        The signals or segments are not used. Before writing:

        - Get the fields used to write the header for this instance.
        - Check each required field.
        - Check that the fields are cohesive with one another.

        Parameters
        ----------
        write_dir : str, optional
            The output directory in which the header is written.
        wfdb_archive : WFDBArchive, optional
            An open .wfdb archive to write the header file to, instead of
            `write_dir`.
        header_encoding : {"classic", "json"}, optional
            The encoding of the header file. JSON headers hold the same fields,
            but cannot be read by versions of WFDB software that predate them.

        Returns
        -------
        N/A

        Notes
        -----
        This function does NOT call `set_defaults`. Essential fields
        must be set beforehand.

        """
        header_fields = {
            field: getattr(self, field, None)
            for field in (*RECORD_SPECS.index, *SEGMENT_SPECS.index)
        }
        header_fields["comments"] = self.comments
        write_fields = _select_record_header_fields(header_fields, multi_segment=True)
        write_fields.extend(SEGMENT_SPECS.index)
        if header_fields["comments"] is not None:
            write_fields.append("comments")
        for field in write_fields:
            self.check_field(field, header_fields=header_fields)
        self._check_field_cohesion(header_fields=header_fields)
        segments = tuple(
            zip(header_fields["seg_name"], header_fields["seg_len"], strict=True)
        )
        self._wr_header_file(
            write_fields,
            write_dir,
            wfdb_archive,
            record_fields=header_fields,
            segments=segments,
            header_encoding=header_encoding,
        )

    def _get_write_fields(self):
        """Get the list of fields used to write the multi-segment header.

        Parameters
        ----------
        N/A

        Returns
        -------
        write_fields : list
            All the default required fields, the user defined fields,
            and their dependencies.

        """
        # Record specification fields
        write_fields = self._get_write_subset("record")

        # Segment specification fields are all mandatory
        write_fields = write_fields + ["seg_name", "seg_len"]

        # Comments
        if self.comments != None:
            write_fields.append("comments")
        return write_fields

    def _set_default(self, field):
        """Set a field to its default value if there is a default.

        Parameters
        ----------
        field : str
            The desired attribute of the object.

        Returns
        -------
        N/A

        """
        # Record specification fields
        if field in RECORD_SPECS:
            # Return if no default to set, or if the field is already present.
            if (
                RECORD_SPECS[field].write_def is None
                or getattr(self, field) is not None
            ):
                return
            setattr(self, field, RECORD_SPECS[field].write_def)

    def _check_field_cohesion(self, *, header_fields=None):
        """Check the cohesion of fields used to write the header.

        Parameters
        ----------
        N/A

        Returns
        -------
        N/A

        """
        n_seg = self.n_seg if header_fields is None else header_fields["n_seg"]
        seg_len = self.seg_len if header_fields is None else header_fields["seg_len"]
        sig_len = self.sig_len if header_fields is None else header_fields["sig_len"]
        # The length of seg_name and seg_len must match n_seg
        for f in ["seg_name", "seg_len"]:
            item = getattr(self, f) if header_fields is None else header_fields[f]
            if len(item) != n_seg:
                raise ValueError(
                    "The length of field: " + f + " does not match field n_seg."
                )

        # Check the sum of the 'seg_len' fields against 'sig_len'
        if np.sum(seg_len) != sig_len:
            raise ValueError(
                "The sum of the 'seg_len' fields do not match the 'sig_len' field"
            )

    def _wr_header_file(
        self,
        write_fields,
        write_dir,
        wfdb_archive=None,
        *,
        record_fields=None,
        segments=None,
        header_encoding="classic",
    ):
        """Write a validated multi-segment header from explicit fields."""
        if record_fields is None:
            record_fields = {
                field: getattr(self, field, None) for field in RECORD_SPECS.index
            }
            record_fields["comments"] = self.comments
        if segments is None:
            segments = tuple(zip(self.seg_name, self.seg_len, strict=True))
        lines = _serialize_multi_header_lines(record_fields, segments, write_fields)
        self._write_header_lines(lines, write_dir, wfdb_archive, header_encoding)

    def _get_sig_segments(self, sig_name=None):
        """Get the numbers of the segments that contain a signal.

        A list of signals returns a dictionary of segment numbers. Only works if
        information about the segments has been read in.

        Parameters
        ----------
        sig_name : str, list
            The name of the signals to be segmented.

        Returns
        -------
        sig_dict : dict
            Segments for each desired signal.
        sig_segs : list
            Segments for the desired signal.

        """
        if self.segments is None:
            raise Exception(
                "The MultiRecord's segments must be read in before this method is called. ie. Call rdheader() with rsegment_fieldsments=True"
            )

        # Default value = all signal names.
        if sig_name is None:
            sig_name = self._get_sig_name()

        if isinstance(sig_name, list):
            sig_dict = {}
            for sig in sig_name:
                sig_dict[sig] = self._get_sig_segments(sig)
            return sig_dict
        elif isinstance(sig_name, str):
            sig_segs = []
            for i in range(self.n_seg):
                if self.seg_name[i] != "~" and sig_name in self.segments[i].sig_name:
                    sig_segs.append(i)
            return sig_segs
        else:
            raise TypeError("sig_name must be a string or a list of strings")

    def _get_sig_name(self):
        """Get the signal names for the entire record.

        Parameters
        ----------
        N/A

        Returns
        -------
        sig_name : str, list
            The name of the signals to be segmented.

        """
        if self.segments is None:
            raise Exception(
                "The MultiRecord's segments must be read in before this method is called. ie. Call rdheader() with rd_segments=True"
            )

        if self.layout == "fixed":
            for i in range(self.n_seg):
                if self.seg_name[i] != "~":
                    sig_name = self.segments[i].sig_name
                    break
        else:
            sig_name = self.segments[0].sig_name

        return sig_name

    def contained_ranges(self, sig_name: str) -> list[tuple[int, int]]:
        """Return the sample ranges that contain values of a signal.

        The ranges are relative to the start of the full record. Does not account for
        NaNs/missing values.

        This function is mainly useful for variable layout records, but can also be
        used for fixed-layout records. Only works if the headers from the individual
        segment records have already been read in.

        Parameters
        ----------
        sig_name : str
            The name of the signal to query.

        Returns
        -------
        ranges : List[Tuple[int, int]]
            Tuple pairs which specify the sample ranges in which the signal is
            contained.
            The second value of each tuple pair will be one beyond the signal index.
            eg. A length 1000 signal would generate a tuple of: (0, 1000), allowing
            selection using signal[0:1000].

        """
        if self.segments is None:
            raise Exception(
                "The MultiRecord's segments must be read in before this method is called. ie. Call rdheader() with rd_segments=True"
            )
        ranges = []
        seg_start = 0

        range_start = None

        # TODO: Add shortcut for fixed-layout records

        # Cannot process segments only because missing segments are None
        # and do not contain length information.
        for seg_num in range(self.n_seg):
            seg_len = self.seg_len[seg_num]
            segment = self.segments[seg_num]

            if seg_len == 0:
                continue

            # Open signal range
            if (
                range_start is None
                and segment is not None
                and sig_name in segment.sig_name
            ):
                range_start = seg_start
            # Close signal range
            elif range_start is not None and (
                segment is None or sig_name not in segment.sig_name
            ):
                ranges.append((range_start, seg_start))
                range_start = None

            seg_start += seg_len

        # Account for final segment
        if range_start is not None:
            ranges.append((range_start, seg_start))

        return ranges

    def contained_combined_ranges(
        self,
        sig_names: Sequence[str],
    ) -> list[tuple[int, int]]:
        """Return the sample ranges that contain all of the given signals.

        The ranges are relative to the start of the full record. Does not account for
        NaNs/missing values.

        This function is mainly useful for variable layout records, but can also be
        used for fixed-layout records. Only works if the headers from the individual
        segment records have already been read in.

        Parameters
        ----------
        sig_names : List[str]
            The names of the signals to query.

        Returns
        -------
        ranges : List[Tuple[int, int]]
            Tuple pairs which specify the sample ranges in which the signal is
            contained.
            The second value of each tuple pair will be one beyond the signal index.
            eg. A length 1000 signal would generate a tuple of: (0, 1000), allowing
            selection using signal[0:1000].

        """
        # TODO: Add shortcut for fixed-layout records

        if len(sig_names) == 0:
            return []

        combined_ranges = self.contained_ranges(sig_names[0])

        if len(sig_names) > 1:
            for name in sig_names[1:]:
                combined_ranges = util.overlapping_ranges(
                    combined_ranges, self.contained_ranges(name)
                )

        return combined_ranges

    get_write_fields = deprecated_internal_method(_get_write_fields)
    set_default = deprecated_internal_method(_set_default)
    check_field_cohesion = deprecated_internal_method(_check_field_cohesion)
    wr_header_file = deprecated_internal_method(_wr_header_file)
    get_sig_name = deprecated_internal_method(_get_sig_name)
    get_sig_segments = deprecated_internal_method(_get_sig_segments)


def wfdb_strptime(time_string: str) -> datetime.time:
    """Given a time string in an acceptable WFDB format, return a datetime.time object.

    Valid formats: SS, MM:SS, HH:MM:SS, all with and without microsec.

    Parameters
    ----------
    time_string : str
        The time to be converted to a datetime.time object.

    Returns
    -------
    datetime.time object
        The time converted from str format.

    """
    n_colons = time_string.count(":")

    if n_colons == 0:
        time_fmt = "%S"
    elif n_colons == 1:
        time_fmt = "%M:%S"
    elif n_colons == 2:
        time_fmt = "%H:%M:%S"

    if "." in time_string:
        time_fmt += ".%f"

    return datetime.datetime.strptime(time_string, time_fmt).time()


# A base time: SS, MM:SS or HH:MM:SS, with optional fractions of a second
_rx_base_time = re.compile(r"\d{1,2}(:\d{1,2}){0,2}(\.\d{1,6})?")


def _parse_base_time_date(base_time: str, base_date: str, record_line: str):
    """Parse the base time and date of a record line, ignoring invalid ones.

    As in the WFDB library, a time or date that is not valid is ignored, with
    a warning, so that the rest of the header can still be read.

    Parameters
    ----------
    base_time : str
        The fifth field of the record line, or "" if there is none.
    base_date : str
        The sixth field of the record line, or "" if there is none.
    record_line : str
        The record line, to show in the warnings.

    Returns
    -------
    base_time : datetime.time or None
        The base time, or None if it is missing or not valid.
    base_date : datetime.date or None
        The base date, or None if it is missing or not valid.

    """
    time = date = None
    if base_time:
        if _rx_base_time.fullmatch(base_time):
            try:
                time = wfdb_strptime(base_time)
            except ValueError:
                pass
        if time is None:
            warnings.warn(
                "The base time is not a valid HH:MM:SS time, so it is ignored. "
                f"Record line: {record_line.strip()!r}",
                stacklevel=3,
            )
    if base_date:
        try:
            date = datetime.datetime.strptime(base_date, "%d/%m/%Y").date()
        except ValueError:
            warnings.warn(
                "The base date is not a valid DD/MM/YYYY date, so it is ignored. "
                f"Record line: {record_line.strip()!r}",
                stacklevel=3,
            )
    return time, date


def _parse_record_line(record_line: str) -> dict:
    """Extract fields from a record line string into a dictionary.

    Parameters
    ----------
    record_line : str
        The record line contained in the header file

    Returns
    -------
    record_fields : dict
        The fields for the given record line.

    """
    # Dictionary for record fields
    record_fields: dict[str, Any] = {}

    # Read string fields from record line
    match = rx_record.fullmatch(record_line)
    if match is None:
        raise HeaderSyntaxError(f"invalid syntax in record line: {record_line!r}")
    (
        record_fields["record_name"],
        record_fields["n_seg"],
        record_fields["n_sig"],
        record_fields["fs"],
        record_fields["counter_freq"],
        record_fields["base_counter"],
        record_fields["sig_len"],
        record_fields["base_time"],
        record_fields["base_date"],
    ) = match.groups(default="")
    # The base time and date are the fifth and sixth fields. Read them whole,
    # rather than the part that the pattern matches, so that a value in
    # another form (such as "05-Feb-2020") is ignored rather than misread.
    fields = record_line.split()
    record_fields["base_time"], record_fields["base_date"] = _parse_base_time_date(
        fields[4] if len(fields) > 4 else "",
        fields[5] if len(fields) > 5 else "",
        record_line,
    )

    for field in _RECORD_SPECS:
        # Replace empty strings with their read defaults (which are
        # mostly None)
        if field in ("base_time", "base_date"):
            continue
        if record_fields[field] == "":
            record_fields[field] = _RECORD_SPECS[field]["read_default"]
        # Typecast non-empty strings for non-string (numerical/datetime)
        # fields
        else:
            if _RECORD_SPECS[field]["allowed_types"] == int_types:
                record_fields[field] = int(record_fields[field])
            elif _RECORD_SPECS[field]["allowed_types"] == float_types:
                record_fields[field] = float(record_fields[field])
                # cast fs to an int if it is close
                if field == "fs":
                    fs = float(record_fields["fs"])
                    # As in WFDB C, a sampling frequency that is not greater
                    # than zero is an error
                    if not 0 < fs < math.inf:
                        raise HeaderSyntaxError(
                            "sampling frequency must be greater than zero: "
                            f"{record_line!r}"
                        )
                    if round(fs, 8) == float(int(fs)):
                        fs = int(fs)
                    record_fields["fs"] = fs

    # A counter frequency that is not greater than zero is not given
    if record_fields["counter_freq"] is not None and not (
        record_fields["counter_freq"] > 0
    ):
        record_fields["counter_freq"] = None

    return record_fields


def _parse_signal_lines(signal_lines):
    """Extract fields from a list of signal line strings into a dictionary.

    Parameters
    ----------
    signal_lines : list
        The name of the signal line that will be used to extact fields.

    Returns
    -------
    signal_fields : dict
        The fields for the given signal line.

    """
    n_sig = len(signal_lines)
    # Dictionary for signal fields
    signal_fields = {}

    # Each dictionary field is a list
    for field in _SIGNAL_SPECS:
        signal_fields[field] = n_sig * [None]
    signal_fields["uncalibrated"] = n_sig * [False]

    # Read string fields from signal line
    for ch in range(n_sig):
        match = rx_signal.fullmatch(signal_lines[ch])
        if match is None:
            raise HeaderSyntaxError(
                f"invalid syntax in signal line: {signal_lines[ch]!r}"
            )
        (
            signal_fields["file_name"][ch],
            signal_fields["fmt"][ch],
            signal_fields["samps_per_frame"][ch],
            signal_fields["skew"][ch],
            signal_fields["byte_offset"][ch],
            signal_fields["adc_gain"][ch],
            signal_fields["baseline"][ch],
            signal_fields["units"][ch],
            signal_fields["adc_res"][ch],
            signal_fields["adc_zero"][ch],
            signal_fields["init_value"][ch],
            signal_fields["checksum"][ch],
            signal_fields["block_size"][ch],
            signal_fields["sig_name"][ch],
        ) = match.groups(default="")
        if signal_fields["units"][ch].startswith("/"):
            signal_fields["units"][ch] = signal_fields["units"][ch][1:]

        raw_gain = signal_fields["adc_gain"][ch]
        signal_fields["uncalibrated"][ch] = raw_gain == "" or float(raw_gain) == 0

        for field in _SIGNAL_SPECS:
            # Replace empty strings with their read defaults (which are mostly None)
            # Note: Never set a field to None. [None]* n_sig is accurate, indicating
            # that different channels can be present or missing.
            if signal_fields[field][ch] == "":
                signal_fields[field][ch] = _SIGNAL_SPECS[field]["read_default"]

                # Special case: missing baseline defaults to ADCzero if present
                if field == "baseline" and signal_fields["adc_zero"][ch] != "":
                    signal_fields["baseline"][ch] = int(signal_fields["adc_zero"][ch])
            # Typecast non-empty strings for numerical fields
            else:
                if _SIGNAL_SPECS[field]["allowed_types"] is int_types:
                    signal_fields[field][ch] = int(signal_fields[field][ch])
                elif _SIGNAL_SPECS[field]["allowed_types"] is float_types:
                    signal_fields[field][ch] = float(signal_fields[field][ch])
                    # Special case: adc_gain of 0 means 200
                    if field == "adc_gain" and signal_fields["adc_gain"][ch] == 0:
                        signal_fields["adc_gain"][ch] = 200.0

    return signal_fields


def _read_segment_lines(segment_lines):
    """Parse segment lines into paired names and lengths."""
    segments = []
    for segment_line in segment_lines:
        match = rx_segment.fullmatch(segment_line)
        if match is None:
            raise HeaderSyntaxError(f"invalid syntax in segment line: {segment_line!r}")
        seg_name, seg_len = match.groups()
        segments.append(_ParsedSegmentLine(seg_name, int(seg_len)))
    return tuple(segments)


def _parse_header_fields(
    header_content: str,
) -> _ParsedSingleSegmentHeader | _ParsedMultiSegmentHeader:
    """Parse a header into its single- or multi-segment field structure."""
    if _is_json_header(header_content):
        # Imported here because the module uses the structures defined above
        from wfdb.io._json_header import _parse_json_header

        return _parse_json_header(header_content)
    header_lines, comment_lines = parse_header_content(header_content)
    record_fields = _ParsedRecordLine(**_parse_record_line(header_lines[0]))
    # The comment is the text right after the "#", spaces included
    comments = tuple(line[1:] for line in comment_lines)

    if record_fields.n_seg is None:
        signals = None
        if len(header_lines) > 1:
            signal_fields = _parse_signal_lines(header_lines[1:])
            signals = tuple(
                _ParsedSignalLine(
                    **{field: signal_fields[field][ch] for field in SIGNAL_SPECS.index},
                    uncalibrated=signal_fields["uncalibrated"][ch],
                )
                for ch in range(len(header_lines) - 1)
            )
        return _ParsedSingleSegmentHeader(record_fields, signals, comments)

    segments = _read_segment_lines(header_lines[1:])
    return _ParsedMultiSegmentHeader(record_fields, segments, comments)
