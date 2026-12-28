import contextlib
import copy
import datetime
import math
import multiprocessing.dummy
import operator
import os
import posixpath
import re
import shutil
import tempfile
import typing
import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd

from wfdb._warnings import _caller_stacklevel
from wfdb.io import _header, _signal, _url, download, util
from wfdb.io._cloud import check_cloud_write, is_cloud_path, staged_cloud_write
from wfdb.io._coreio import (
    READ_URI_PROTOCOLS,
    _check_source_pn_dir,
    _fsspec_open,
    _join_path,
    _split_path,
    warn_deprecated_pn_dir,
)
from wfdb.io._deprecation import deprecated_internal_method, deprecated_legacy_name
from wfdb.io.archive import WFDBArchive, archive_for_writing, is_archive_path
from wfdb.io.header import _decode_header_bytes
from wfdb.io.headers import (
    MultiSegmentHeader,
    MultiSegmentHeaderBundle,
    SingleSegmentHeader,
    _from_parsed_header,
)
from wfdb.io.metadata import RecordMetadata, _from_record
from wfdb.io.signal_values import RecordData

if typing.TYPE_CHECKING:
    from wfdb.io.annotation import Annotation
    from wfdb.io.segment_values import SegmentedRecordData

# -------------- WFDB Signal Calibration and Classification ---------- #


# Unit scales used for default display scales. The unit scale that the
# class should measure. 'No Unit' will also be allowed in all cases.
# * Will it always be 1?
unit_scale = {
    "voltage": ["pV", "nV", "uV", "mV", "V", "kV"],
    "temperature": ["C", "F"],
    "pressure": ["mmHg"],
    "no_unit": ["NU"],
    "percentage": ["%"],
    "heart_rate": ["bpm"],
}

"""
Signal classes that WFDB signals should fall under. The indexes are the
abbreviated class names.

Notes
-----
This will be used to automatically classify signals in classes based
on their names.

"""

SIGNAL_CLASSES = pd.DataFrame(
    index=[
        "bp",
        "co2",
        "co",
        "ecg",
        "eeg",
        "emg",
        "eog",
        "hr",
        "mmg",
        "o2",
        "pleth",
        "resp",
        "scg",
        "stat",
        "st",
        "temp",
        "unknown",
    ],
    columns=["description", "unit_scale", "signal_names"],
    data=[
        ["Blood Pressure", "pressure", ["bp", "abp", "pap", "cvp"]],  # bp
        ["Carbon Dioxide", "percentage", ["co2", "pco2"]],  # co2
        ["Carbon Monoxide", "percentage", ["co"]],  # co
        [
            "Electrocardiogram",
            "voltage",
            ["i", "ii", "iii", "iv", "v", "avr"],
        ],  # ecg
        ["Electroencephalogram", "voltage", ["eeg"]],  # eeg
        ["Electromyograph", "voltage", ["emg"]],  # emg
        ["Electrooculograph", "voltage", ["eog"]],  # eog
        ["Heart Rate", "heart_rate", ["hr"]],  # hr
        ["Magnetomyograph", "voltage", ["mmg"]],  # mmg
        ["Oxygen", "percentage", ["o2", "spo2"]],  # o2
        ["Plethysmograph", "pressure", ["pleth"]],  # pleth
        ["Respiration", "no_unit", ["resp"]],  # resp
        ["Seismocardiogram", "no_unit", ["scg"]],  # scg
        ["Status", "no_unit", ["stat", "status"]],  # stat
        ["ST Segment", "", ["st"]],  # st. This is not a signal?
        ["Temperature", "temperature", ["temp"]],  # temp
        ["Unknown Class", "no_unit", []],  # unknown. special class.
    ],
)

"""
All of the default units to be used if the value for unit
while reading files returns "N/A".

Note
----
All of the key values here are in all lowercase characters
to remove duplicates by different cases.

"""

SIG_UNITS = {
    "a": "uV",
    "abdomen": "uV",
    "abdo": "V",
    "abp": "mmHg",
    "airflow": "V",
    "ann": "units",
    "art": "mmHg",
    "atip": "mV",
    "av": "mV",
    "bp": "mmHg",
    "c": "uV",
    "c.o.": "lpm",
    "co": "Lpm",
    "cs": "mV",
    "cvp": "mmHg",
    "direct": "uV",
    "ecg": "mV",
    "edr": "units",
    "eeg": "mV",
    "emg": "mV",
    "eog": "mV",
    "event": "mV",
    "f": "uV",
    "fecg": "mV",
    "fhr": "bpm",
    "foobar": "mmHg",
    "hr": "bpm",
    "hva": "mV",
    "i": "mV",
    "ibp": "mmHg",
    "mcl": "mV",
    "nbp": "mmHg",
    "o": "uV",
    "p": "mmHg",
    "pap": "mmHg",
    "pawp": "mmHg",
    "pcg": "mV",
    "pleth": "mV",
    "pr": "bpm",
    "pulse": "bpm",
    "record": "mV",
    "resp": "l",
    "sao2": "%",
    "so2": "%",
    "spo2": "%",
    "sv": "ml",
    "t": "uV",
    "tblood": "degC",
    "temp": "degC",
    "thorax": "mV",
    "thor": "V",
    "v": "mV",
    "uc": "nd",
    "vtip": "mV",
}


class SourceSegment(typing.NamedTuple):
    """The range of a flattened record's frames that came from one segment.

    `Record.source_segments` holds one of these for each segment of a
    multi-segment record whose time range overlaps the returned selection,
    even when it has no selected channel values. It unpacks and compares like
    a ``(name, start, stop)`` tuple.

    Attributes
    ----------
    name : str
        The name of the segment, or ``"~"`` for an empty segment.
    start : int
        The first frame of the segment in the flattened record.
    stop : int
        The frame after the last frame of the segment, so that the segment
        covers ``start`` to ``stop - 1``.

    """

    name: str
    start: int
    stop: int

    @property
    def n_frames(self) -> int:
        """Return the number of frames contributed to the returned record."""
        return self.stop - self.start

    @property
    def kind(self) -> typing.Literal["gap", "data"]:
        """Distinguish a gap from a source segment with signal data."""
        return "gap" if self.name == "~" else "data"


@dataclass(frozen=True)
class SegmentView:
    """Describe one segment in a preserved multi-segment record view.

    Frame offsets are relative to the returned ``MultiRecord``, with an
    exclusive ``stop``. A layout header has kind ``"layout"``;
    an empty ``"~"`` segment has kind ``"gap"``. A non-gap segment remains
    kind ``"data"`` even if its ``Record`` was not loaded because the selected
    channels are absent. The descriptor is a snapshot of the current segment
    name and length fields; it does not load a segment or its samples.
    """

    index: int
    name: str
    start: int
    stop: int
    kind: typing.Literal["layout", "gap", "data"]

    @property
    def n_frames(self) -> int:
        """Return the number of frames in this segment of the view."""
        return self.stop - self.start


@dataclass(frozen=True)
class SourceSelection:
    """Describe a loaded record's selection in source-header coordinates.

    ``start`` is inclusive and ``stop`` is exclusive, in base sample frames
    from the beginning of the source record. ``channels`` contains requested
    indices into ``source_signal_header.signals``, in requested order. A
    variable-layout read with ``force_channels=False`` may omit some of them
    from the returned view. For a multi-segment source, the frame coordinates
    refer to its main header, even when the returned record is combined.
    """

    start: int
    stop: int
    channels: tuple[int, ...]


class _SegmentReadSelection(typing.NamedTuple):
    """Keep a segment's source range and selected channels together."""

    number: int
    start: int
    stop: int
    channels: tuple[int, ...]


def _validated_count(value, name):
    """Validate a count assigned through a readable record alias."""
    if value is None:
        return None
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(f"{name} must be a non-negative integer")
    try:
        count = operator.index(value)
    except TypeError as error:
        raise TypeError(f"{name} must be a non-negative integer") from error
    if count < 0:
        raise ValueError(f"{name} must be a non-negative integer")
    return count


def _validated_signal_array(value, name, dimensions, kind):
    """Check the shape and dtype of an array assigned through a readable alias."""
    dtype_kinds = "f" if kind == "physical" else "iu"
    if (
        not isinstance(value, np.ndarray)
        or value.ndim != dimensions
        or value.dtype.kind not in dtype_kinds
    ):
        numeric_kind = "floating" if kind == "physical" else "integer"
        raise TypeError(f"{name} must be a {dimensions}D {numeric_kind} NumPy array")


def _validated_signal_alias(value, name, *, expanded, kind):
    """Validate a readable signal alias without changing its array values."""
    if value is None:
        return None
    if not expanded:
        _validated_signal_array(value, name, 2, kind)
        return value
    if not isinstance(value, (list, tuple)):
        raise TypeError(f"{name} must be a list or tuple of 1D arrays")
    for channel, array in enumerate(value):
        _validated_signal_array(array, f"{name}[{channel}]", 1, kind)
    # The existing writer requires a list for expanded values.
    return list(value) if isinstance(value, tuple) else value


def _positive_samples_per_frame(value, channel):
    """Return a channel's positive integer samples-per-frame value."""
    message = f"samples_per_frame[{channel}] must be a positive integer"
    if isinstance(value, (bool, np.bool_)):
        raise TypeError(message)
    try:
        count = operator.index(value)
    except TypeError as error:
        raise TypeError(message) from error
    if count < 1:
        raise ValueError(message)
    return count


def _check_field_value(
    field, item, required_channels="all", *, signal_snapshot=None, lookup
):
    """Validate an explicit field value with the existing WFDB rules."""
    if signal_snapshot is not None and field in _header.SIGNAL_SPECS.index:
        if item is not None and not isinstance(item, list):
            raise TypeError("Field `%s` must be a list." % field)
        item = (
            [getattr(channel, field) for channel in signal_snapshot.channels]
            if field in signal_snapshot.present_fields
            else None
        )
    if item is None:
        raise Exception("Missing field required: %s" % field)

    # We should have a list specifying these automatically.

    # Whether the item should be a list. Watch out for required_channels for
    # `segments`
    expect_list = True if field in LIST_FIELDS else False

    # Check the type of the field (and of its elements if it should
    # be a list)
    _check_item_type(
        item,
        field_name=field,
        allowed_types=ALLOWED_TYPES[field],
        expect_list=expect_list,
        required_channels=required_channels,
    )

    # Individual specific field checks
    if field in ["d_signal", "p_signal"]:
        check_np_array(
            item=item,
            field_name=field,
            ndim=2,
            parent_class=(lambda f: np.integer if f == "d_signal" else np.floating)(
                field
            ),
        )
    elif field in ["e_d_signal", "e_p_signal"]:
        for ch in range(len(item)):
            check_np_array(
                item=item[ch],
                field_name=field,
                ndim=1,
                parent_class=(
                    lambda f: np.integer if f == "e_d_signal" else np.floating
                )(field),
                channel_num=ch,
            )

    # Record specification fields
    elif field == "record_name":
        if _header._RECORD_NAME.fullmatch(item) is None:
            raise ValueError(f"record_name {_header._RECORD_NAME_RULE}")
    elif field == "n_seg":
        if item <= 0:
            raise ValueError("n_seg must be a positive integer")
    elif field == "n_sig":
        if item <= 0:
            raise ValueError("n_sig must be a positive integer")
    elif field == "fs":
        if item <= 0:
            raise ValueError("fs must be a positive number")
    elif field == "counter_freq":
        if item <= 0:
            raise ValueError("counter_freq must be a positive number")
    elif field == "base_counter":
        if item <= 0:
            raise ValueError("base_counter must be a positive number")
    elif field == "sig_len":
        if item < 0:
            raise ValueError("sig_len must be a non-negative integer")

    # Signal specification fields
    elif field in _header.SIGNAL_SPECS.index:
        file_names = (
            [channel.file_name for channel in signal_snapshot.channels]
            if signal_snapshot is not None
            else lookup("file_name")
        )
        formats = (
            [channel.fmt for channel in signal_snapshot.channels]
            if signal_snapshot is not None
            else lookup("fmt")
        )
        if required_channels == "all":
            required_channels = range(len(item))

        for ch in range(len(item)):
            # If the element is allowed to be None
            if ch not in required_channels:
                if item[ch] is None:
                    continue

            if field == "file_name":
                # Check for file_name characters. A null signal (format
                # 0), as in the layout header of a variable layout
                # multi-segment record, has no file and uses '~'.
                if item[ch] == "~" and formats[ch] == "0":
                    pass
                elif re.fullmatch(r"[-\w]+\.?[\w]+", item[ch]) is None:
                    raise ValueError(
                        "File names should only contain alphanumerics, hyphens, and an extension. eg. record-100.dat"
                    )
                # Check that dat files are grouped together
                if not util.is_monotonic(file_names):
                    raise ValueError(
                        "Signals in a record that share a given file must be consecutive."
                    )
            elif field == "fmt":
                # Format 0 is a null signal, which has no samples and
                # no file
                if item[ch] == "0" and file_names[ch] == "~":
                    pass
                elif item[ch] not in _signal.DAT_FMTS:
                    raise ValueError(
                        "File formats must be valid WFDB dat formats:",
                        _signal.DAT_FMTS,
                    )
            elif field == "samps_per_frame":
                if item[ch] < 1:
                    raise ValueError("samps_per_frame values must be positive integers")
            elif field == "skew":
                if item[ch] < 0:
                    raise ValueError("skew values must be non-negative integers")
            elif field == "byte_offset":
                if item[ch] < 0:
                    raise ValueError("byte_offset values must be non-negative integers")
            elif field == "adc_gain":
                if not 0 < item[ch] < math.inf:
                    raise ValueError("adc_gain values must be positive finite numbers")
            elif field == "baseline":
                # Original WFDB library 10.5.24 only has 4 bytes for baseline.
                if item[ch] < -2147483648 or item[ch] > 2147483648:
                    raise ValueError(
                        "baseline values must be between -2147483648 (-2^31) and 2147483647 (2^31 -1)"
                    )
            elif field == "units":
                if item[ch] == "":
                    raise ValueError("units strings may not be empty.")
                if re.search(r"\s", item[ch]):
                    raise ValueError("units strings may not contain whitespaces.")
            elif field == "adc_res":
                if item[ch] < 0:
                    raise ValueError("adc_res values must be non-negative integers")
            elif field == "block_size":
                if item[ch] < 0:
                    raise ValueError("block_size values must be non-negative integers")
            elif field == "sig_name":
                if item[ch][:1].isspace() or item[ch][-1:].isspace():
                    raise ValueError(
                        "sig_name strings may not begin or end with whitespace."
                    )
                if re.search(r"[\x00-\x1f\x7f-\x9f]", item[ch]):
                    raise ValueError(
                        "sig_name strings may not contain control characters."
                    )
                if len(set(item)) != len(item):
                    raise ValueError("sig_name strings must be unique.")

    elif field == "comments":
        for comment in item:
            if comment.startswith("#"):
                print(
                    "Note: comment strings do not need to begin with '#'. This library adds them automatically."
                )
            if re.search("[\t\n\r\f\v]", comment):
                raise ValueError(
                    "comments may not contain tabs or newlines (they may contain spaces and underscores)."
                )

    # Segment specification fields
    elif field in _header.SEGMENT_SPECS.index:
        for ch in range(len(item)):
            if field == "seg_name":
                # Segment names are record names, or '~' for a null segment
                if item[ch] == "~":
                    continue
                if _header._RECORD_NAME.fullmatch(item[ch]) is None:
                    raise ValueError(
                        f"Non-null segment names {_header._RECORD_NAME_RULE}. "
                        "Null segment names must be set to '~'"
                    )
            elif field == "seg_len":
                # For records with more than 1 segment, the first
                # segment may be the layout specification segment
                # with a length of 0
                min_len = 0 if ch == 0 else 1
                if item[ch] < min_len:
                    raise ValueError(
                        "seg_len values must be positive integers. Only seg_len[0] may be 0 to indicate a layout segment"
                    )


class BaseRecord:
    """The base WFDB class extended by the Record and MultiRecord classes.

    Attributes
    ----------
    record_name : str, optional
        The name of the WFDB record to be read, without any file
        extensions. If the argument contains any path delimiter
        characters, the argument will be interpreted as PATH/BASE_RECORD.
        Both relative and absolute paths are accepted. If `pn_dir` is set,
        the files are read from PhysioNet, and folders in the database may be
        given in `record_name`, in `pn_dir`, or split between them. Otherwise,
        files are searched for locally, or when `record_name` is a
        supported cloud URI, they are read directly from cloud storage
        via `fsspec`. Supported URIs: `s3://`, `gs://`, `az://`,
        `azureml://`, `memory://`, `physionet://`. Other than for `memory://`
        and `physionet://`, install the appropriate `fsspec` backend (e.g.,
        `s3fs`, `gcsfs`, `adlfs`). `physionet://` URIs read from PhysioNet,
        including restricted databases after `physionet login`.
    n_sig : int, optional
        Declared number of signal channels. Editing it does not resize loaded
        arrays or per-channel fields; record writers check the relevant counts.
    n_signals : int, optional
        Readable alias for ``n_sig``. Both names use the same stored value. The
        new name requires a non-negative integer or ``None`` on assignment.
    fs : int, float, optional
        The sampling frequency of the record.
    counter_freq : float, optional
        The frequency used to start counting.
    base_counter : float, optional
        The counter used at the start of the file.
    sig_len : int, optional
        The number of base sample frames in the current record view.
    n_frames : int, optional
        Readable alias for ``sig_len``. Expanded channels may contain more
        than one sample per frame. The new name requires a non-negative
        integer or ``None`` on assignment.
    base_time : datetime.time, optional
        The time of day at the beginning of the record.
    base_date : datetime.date, optional
        The date at the beginning of the record.
    base_datetime : datetime.datetime, optional
        The date and time at the beginning of the record, equivalent to
        `datetime.combine(base_date, base_time)`.
    comments : list, optional
        A list of string comments to be written to the header file.
    sig_name : list of str, optional
        A list of strings giving the signal name of each signal channel.
    signal_names : list of str, optional
        Readable alias for ``sig_name``. Both names refer to the same list.

    """

    # The base WFDB class extended by the Record and MultiRecord classes.
    def __init__(
        self,
        record_name=None,
        n_sig=None,
        fs=None,
        counter_freq=None,
        base_counter=None,
        sig_len=None,
        base_time=None,
        base_date=None,
        base_datetime=None,
        comments=None,
        sig_name=None,
        *,
        signal_names=None,
        n_signals=None,
        n_frames=None,
    ):
        if signal_names is not None:
            if sig_name is not None:
                raise TypeError("cannot specify both sig_name and signal_names")
            sig_name = signal_names
        if n_signals is not None:
            if n_sig is not None:
                raise TypeError("cannot specify both n_sig and n_signals")
        if n_frames is not None and sig_len is not None:
            raise TypeError("cannot specify both sig_len and n_frames")

        self.record_name = record_name
        self.n_sig = n_sig
        if n_signals is not None:
            self.n_signals = n_signals
        self.fs = fs
        self.counter_freq = counter_freq
        self.base_counter = base_counter
        self.sig_len = sig_len
        if n_frames is not None:
            self.n_frames = n_frames
        if base_datetime is not None:
            if base_time is not None:
                raise TypeError("cannot specify both base_time and base_datetime")
            if base_date is not None:
                raise TypeError("cannot specify both base_date and base_datetime")
            self.base_datetime = base_datetime
        else:
            self.base_time = base_time
            self.base_date = base_date
        self.comments = comments
        self.sig_name = sig_name

    @property
    def signal_names(self):
        """Return the mutable name list, also available as ``sig_name``."""
        return self.sig_name

    @signal_names.setter
    def signal_names(self, value):
        self.sig_name = value

    @property
    def n_signals(self):
        """Return the declared channel count, also available as ``n_sig``."""
        return self.n_sig

    @n_signals.setter
    def n_signals(self, value):
        self.n_sig = _validated_count(value, "n_signals")

    @property
    def n_frames(self):
        """Return the base frame count, also available as ``sig_len``."""
        return self.sig_len

    @n_frames.setter
    def n_frames(self, value):
        self.sig_len = _validated_count(value, "n_frames")

    def __getstate__(self):
        """Serialize records without private read provenance."""
        state = object.__getstate__(self)
        if isinstance(state, tuple):
            attributes, slots = state
            if attributes is not None:
                attributes = attributes.copy()
                attributes.pop("_read_source", None)
            return attributes, slots
        if state is not None:
            state = state.copy()
            state.pop("_read_source", None)
        return state

    def __copy__(self):
        """Copy a record while retaining its immutable read provenance."""
        result = object.__new__(type(self))
        result.__dict__.update(self.__dict__)
        state = object.__getstate__(self)
        if isinstance(state, tuple) and state[1] is not None:
            for name, value in state[1].items():
                setattr(result, name, value)
        return result

    def __deepcopy__(self, memo):
        """Deep-copy a record while retaining its read provenance."""
        result = object.__new__(type(self))
        memo[id(self)] = result
        result.__dict__.update(copy.deepcopy(self.__dict__, memo))
        state = object.__getstate__(self)
        if isinstance(state, tuple) and state[1] is not None:
            for name, value in state[1].items():
                setattr(result, name, copy.deepcopy(value, memo))
        return result

    @property
    def source_header(self) -> SingleSegmentHeader | MultiSegmentHeader | None:
        """Return the original immutable source header, if this object was read.

        This describes the unselected source, including its file layout and
        stored skew. An omitted source length remains ``None``. It is
        independent of later edits to this record. In-memory records and
        records restored from pickle have no retained source header.
        """
        source = getattr(self, "_read_source", None)
        return None if source is None else _from_parsed_header(source.header)

    @property
    def source_signal_header(self) -> SingleSegmentHeader | None:
        """Return the source header defining selected channel indices.

        For a single-segment source, this is ``source_header``. For a
        variable-layout source, this is its layout header; for a fixed-layout
        source, it is a non-gap segment header already loaded by the read.
        It is ``None`` when there is no retained source or no segment header
        was loaded.
        """
        source = getattr(self, "_read_source", None)
        if source is None:
            return None
        if isinstance(source.header, _header._ParsedSingleSegmentHeader):
            return _from_parsed_header(source.header)
        if source.signal_header is None:
            return None
        return _from_parsed_header(source.signal_header)

    @property
    def source_selection(self) -> SourceSelection | None:
        """Return the frame and channel selection from the source, if known.

        Frame coordinates refer to ``source_header``; channel indices refer
        to ``source_signal_header``. Frame offsets differ from those in
        ``source_segments``, which refer to the returned view.
        In-memory records and records restored from pickle return ``None``.
        """
        source = getattr(self, "_read_source", None)
        if source is None:
            return None
        return SourceSelection(source.start, source.stop, source.channels)

    @property
    def base_datetime(self):
        if self.base_date is None or self.base_time is None:
            return None
        else:
            return datetime.datetime.combine(date=self.base_date, time=self.base_time)

    @base_datetime.setter
    def base_datetime(self, value):
        if value is None:
            self.base_date = None
            self.base_time = None
        elif isinstance(value, datetime.datetime) and value.tzinfo is None:
            self.base_date = value.date()
            self.base_time = value.time()
        else:
            raise TypeError(f"invalid base_datetime value: {value!r}")

    def get_frame_number(self, time_value):
        """Convert a time value to a frame number.

        A time value may be specified as:

        - An integer or floating-point number, representing the number of
          WFDB frames elapsed from the start of the record.
        - A `datetime.timedelta` object, representing elapsed time from the
          start of the record.
        - A `datetime.datetime` object, representing an absolute date and
          time (if the record starting time is known.)

        Note that this function may return a value that is less than zero
        or greater than the actual length of the record.

        Parameters
        ----------
        time_value : number or timedelta or datetime
            A time value.

        Returns
        -------
        frame_number : float
            Frame number (possibly a fractional frame number).

        """
        if hasattr(time_value, "__float__"):
            return float(time_value)

        if isinstance(time_value, datetime.datetime):
            if not self.base_datetime:
                raise ValueError(
                    "base_datetime is unknown; cannot convert absolute "
                    "date/time to a frame number"
                )
            time_value -= self.base_datetime

        if isinstance(time_value, datetime.timedelta):
            return time_value.total_seconds() * self.fs

        raise TypeError(f"invalid time value: {time_value!r}")

    def get_elapsed_time(self, time_value):
        """Convert a time value to an elapsed time in seconds.

        A time value may be specified as:

        - An integer or floating-point number, representing the number of
          WFDB frames elapsed from the start of the record.
        - A `datetime.timedelta` object, representing elapsed time from the
          start of the record.
        - A `datetime.datetime` object, representing an absolute date and
          time (if the record starting time is known.)

        Parameters
        ----------
        time_value : number or timedelta or datetime
            A time value.

        Returns
        -------
        elapsed_time : timedelta
            Elapsed time from the start of the record.

        """
        time_value = self.get_frame_number(time_value)
        return datetime.timedelta(seconds=time_value / self.fs)

    def get_absolute_time(self, time_value):
        """Convert a time value to an absolute date and time.

        A time value may be specified as:

        - An integer or floating-point number, representing the number of
          WFDB frames elapsed from the start of the record.
        - A `datetime.timedelta` object, representing elapsed time from the
          start of the record.
        - A `datetime.datetime` object, representing an absolute date and
          time (if the record starting time is known.)

        Parameters
        ----------
        time_value : number or timedelta or datetime
            A time value.

        Returns
        -------
        absolute_time : datetime
            Absolute date and time.

        """
        time_value = self.get_elapsed_time(time_value)
        if not self.base_datetime:
            raise ValueError(
                "base_datetime is unknown; cannot convert frame number "
                "to an absolute date/time"
            )
        return time_value + self.base_datetime

    def check_field(
        self,
        field,
        required_channels="all",
        *,
        signal_snapshot=None,
        header_fields: Mapping[str, object] | None = None,
    ):
        """Check whether a single field is valid in its basic form.

        Does not check compatibility with other fields.

        Parameters
        ----------
        field : str
            The field name.
        required_channels : list, optional
            Used for signal specification fields. All channels are
            checked for their integrity if present, but channels that do
            not lie in this field may be None.
        signal_snapshot : _SignalFieldSnapshot, optional
            Current channel fields to validate during a header write.
        header_fields : mapping, optional
            Captured field values to validate during a header write.

        Returns
        -------
        N/A

        Notes
        -----
        This function is called from wrheader to check fields before
        writing. It is also supposed to be usable at any point to
        check a specific field.

        """
        item = (
            header_fields[field] if header_fields is not None else getattr(self, field)
        )
        lookup = (
            header_fields.__getitem__
            if header_fields is not None
            else lambda name: getattr(self, name)
        )
        _check_field_value(
            field,
            item,
            required_channels,
            signal_snapshot=signal_snapshot,
            lookup=lookup,
        )

    def _check_read_inputs(
        self, sampfrom, sampto, channels, physical, smooth_frames, return_res
    ):
        """Ensure that input read parameters (from rdsamp) are valid for the record.

        Parameters
        ----------
        sampfrom : int
            The starting sample number to read for all channels.
        sampto : int, 'end'
            The sample number at which to stop reading for all channels.
            Reads the entire duration by default.
        channels : list
            List of integer indices specifying the channels to be read.
            Reads all channels by default.
        physical : bool
            Specifies whether to return signals in physical units in the
            `p_signal` field (True), or digital units in the `d_signal`
            field (False).
        smooth_frames : bool
            Whether to return an (MxN) uniform numpy array in `d_signal`
            or `p_signal` (True), or a list of 1d arrays containing every
            sample in `e_d_signal` or `e_p_signal` (False). In uniform mode,
            samples within each frame are averaged when a channel has more
            than one sample per frame. This option also determines the output
            structure when every channel has one sample per frame.
        return_res : int
            The numpy array dtype of the returned signals. Options are: 64,
            32, 16, and 8, where the value represents the numpy int or float
            dtype. Note that the value cannot be 8 when physical is True
            since there is no float8 format.

        Returns
        -------
        N/A

        """
        from wfdb.io._read_model import _check_read_inputs

        _check_read_inputs(
            self.sig_len, self.n_sig, sampfrom, sampto, channels, physical, return_res
        )

    def _adjust_datetime(self, sampfrom: int):
        """Adjust date and time fields to reflect user input if possible.

        Helper function for the `_arrange_fields` of both Record and
        MultiRecord objects.

        Parameters
        ----------
        sampfrom : int
            The starting sample number to read for all channels.

        Returns
        -------
        N/A

        """
        from wfdb.io._read_model import _adjust_time

        self.base_date, self.base_time = _adjust_time(
            self.base_date, self.base_time, self.fs, sampfrom
        )

    check_read_inputs = deprecated_internal_method(_check_read_inputs)


class Record(BaseRecord, _header.HeaderMixin, _signal.SignalMixin):
    """The class representing single segment WFDB records.

    Record objects can be created using the initializer, by reading a WFDB
    header with `rdheader`, or a WFDB record (header and associated dat files)
    with `rdrecord`.

    The attributes of the Record object give information about the record as
    specified by the WFDB specification:
    https://github.com/wfdb/wfdb-spec/blob/v2.0.0/spec/encodings/header-files.md

    In addition, the d_signal and p_signal attributes store the digital and
    physical signals of WFDB records with at least one channel.

    Attributes
    ----------
    p_signal : ndarray, optional
        An (MxN) 2d numpy array, where M is the signal length. Gives the
        physical signal values. When writing a uniform record, these values
        are converted to digital if ``d_signal`` is absent. If fmt is set,
        gain and baseline must be set or unset together. If fmt is unset, gain
        and baseline must both be unset.
    d_signal : ndarray, optional
        An (MxN) 2d numpy array, where M is the signal length. Gives the
        digital signal values. The dtype must be an integer type. When both
        uniform forms are present, the writer uses these digital values. The
        arrays are independent; editing one does not update the other.
    e_p_signal : list of ndarray, optional
        The expanded physical conversion of the signal as a list of 1d numpy arrays.
    e_d_signal : list of ndarray, optional
        The expanded digital conversion of the signal as a list of 1d numpy arrays.
    physical_signals, digital_signals : ndarray, optional
        Readable aliases for ``p_signal`` and ``d_signal``. Each is a 2D array
        with one value per channel per base frame.
    expanded_physical_signals, expanded_digital_signals : list of ndarray, optional
        Readable aliases for ``e_p_signal`` and ``e_d_signal``. Each channel has
        its own 1D array, retaining every sample in each base frame.
    record_name : str, optional
        The name of the WFDB record to be read, without any file
        extensions. If the argument contains any path delimiter
        characters, the argument will be interpreted as PATH/BASE_RECORD.
        Both relative and absolute paths are accepted. If `pn_dir` is set,
        the files are read from PhysioNet, and folders in the database may be
        given in `record_name`, in `pn_dir`, or split between them. Otherwise,
        files are searched for locally, or when `record_name` is a
        supported cloud URI, they are read directly from cloud storage
        via `fsspec`. Supported URIs: `s3://`, `gs://`, `az://`,
        `azureml://`, `memory://`, `physionet://`. Other than for `memory://`
        and `physionet://`, install the appropriate `fsspec` backend (e.g.,
        `s3fs`, `gcsfs`, `adlfs`). `physionet://` URIs read from PhysioNet,
        including restricted databases after `physionet login`.
    n_sig : int, optional
        Declared number of signal channels.
    n_signals : int, optional
        Readable alias for ``n_sig``.
    fs : float, optional
        The sampling frequency of the record.
    counter_freq : float, optional
        The frequency used to start counting.
    base_counter : float, optional
        The counter used at the start of the file.
    sig_len : int, optional
        The number of base sample frames in the current record view.
    n_frames : int, optional
        Readable alias for ``sig_len``.
    base_time : datetime.time, optional
        The time of day at the beginning of the record.
    base_date : datetime.date, optional
        The date at the beginning of the record.
    base_datetime : datetime.datetime, optional
        The date and time at the beginning of the record, equivalent to
        `datetime.combine(base_date, base_time)`.
    file_name : list, optional
        The name of the signal file of each signal. The signals are written
        to these files, which are not renamed when `record_name` is changed:
        to save a copy of a record under a new name, set both.
    fmt : list, optional
        A list of strings giving the WFDB format of each file used to store each
        channel. Accepted formats are: '80','212','16','24', and '32'. There are
        other WFDB formats as given by the WFDB specification:
        https://github.com/wfdb/wfdb-spec/blob/v2.0.0/spec/encodings/signal-files.md
        but this library will not write (though it will read) those file types.
    formats : list of str, optional
        Readable alias for ``fmt``. Both names refer to the same per-channel
        list of known WFDB storage formats. Format ``0`` represents a null
        channel in a layout header. Some readable formats cannot be written.
    samps_per_frame : list of int, optional
        The number of samples in one base frame for each channel.
    samples_per_frame : list of int, optional
        Readable alias for ``samps_per_frame``. Both names refer to the same
        list. The new name accepts a list of positive integers or ``None``.
    skew : float, optional
        The offset used to allign signals.
    byte_offset : int, optional
        The byte offset used to allign signals.
    adc_gain : list, optional
        A list of numbers specifying the ADC gain.
    baseline : list, optional
        A list of integers specifying the digital baseline.
    units : list, optional
        A list of strings giving the units of each signal channel.
    adc_res: int, optional
        The value produced by the ADC given a given Volt input.
    adc_zero: int, optional
        The value produced by the ADC given a 0 Volt input.
    init_value : list, optional
        The initial value of the signal.
    checksum : list, int, optional
        The checksum of the signal.
    block_size : str, optional
        The dimensions of the field data.
    sig_name : list, optional
        A list of strings giving the signal name of each signal channel.
    signal_names : list of str, optional
        Readable alias for ``sig_name``.
    comments : list, optional
        A list of string comments to be written to the header file.
    source_segments : list of SourceSegment, optional
        For a record flattened from a multi-segment record, the name of each
        overlapping source segment and its range of the returned frames, as
        `SourceSegment` tuples of ``(name, start, stop)``. Empty segments have
        the name ``"~"``. A named segment may have no selected channel values.
        The zero-length layout header is omitted. This metadata is kept in
        memory and is not written to a WFDB header.

    Examples
    --------
    >>> import wfdb
    >>> record = wfdb.Record(record_name='r1', fs=250, n_sig=2, sig_len=1000,
    ...                      file_name=['r1.dat', 'r1.dat'])

    """

    def __init__(
        self,
        p_signal=None,
        d_signal=None,
        e_p_signal=None,
        e_d_signal=None,
        record_name=None,
        n_sig=None,
        fs=None,
        counter_freq=None,
        base_counter=None,
        sig_len=None,
        base_time=None,
        base_date=None,
        base_datetime=None,
        file_name=None,
        fmt=None,
        samps_per_frame=None,
        skew=None,
        byte_offset=None,
        adc_gain=None,
        baseline=None,
        units=None,
        adc_res=None,
        adc_zero=None,
        init_value=None,
        checksum=None,
        block_size=None,
        sig_name=None,
        comments=None,
        source_segments=None,
        *,
        signal_names=None,
        n_signals=None,
        n_frames=None,
        samples_per_frame=None,
        formats=None,
        physical_signals=None,
        digital_signals=None,
        expanded_physical_signals=None,
        expanded_digital_signals=None,
    ):
        # Note the lack of the 'n_seg' field. Single segment records cannot
        # have this field. Even n_seg = 1 makes the header a multi-segment
        # header.
        if samples_per_frame is not None and samps_per_frame is not None:
            raise TypeError("cannot specify both samps_per_frame and samples_per_frame")
        if formats is not None and fmt is not None:
            raise TypeError("cannot specify both fmt and formats")
        signal_aliases = (
            ("p_signal", "physical_signals", p_signal, physical_signals),
            ("d_signal", "digital_signals", d_signal, digital_signals),
            (
                "e_p_signal",
                "expanded_physical_signals",
                e_p_signal,
                expanded_physical_signals,
            ),
            (
                "e_d_signal",
                "expanded_digital_signals",
                e_d_signal,
                expanded_digital_signals,
            ),
        )
        for old_name, new_name, old_value, new_value in signal_aliases:
            if old_value is not None and new_value is not None:
                raise TypeError(f"cannot specify both {old_name} and {new_name}")
        super().__init__(
            record_name=record_name,
            n_sig=n_sig,
            fs=fs,
            counter_freq=counter_freq,
            base_counter=base_counter,
            sig_len=sig_len,
            base_time=base_time,
            base_date=base_date,
            base_datetime=base_datetime,
            comments=comments,
            sig_name=sig_name,
            signal_names=signal_names,
            n_signals=n_signals,
            n_frames=n_frames,
        )

        self.p_signal = p_signal
        self.d_signal = d_signal
        self.e_p_signal = e_p_signal
        self.e_d_signal = e_d_signal
        if physical_signals is not None:
            self.physical_signals = physical_signals
        if digital_signals is not None:
            self.digital_signals = digital_signals
        if expanded_physical_signals is not None:
            self.expanded_physical_signals = expanded_physical_signals
        if expanded_digital_signals is not None:
            self.expanded_digital_signals = expanded_digital_signals

        self.file_name = file_name
        self.fmt = fmt
        if formats is not None:
            self.formats = formats
        self.samps_per_frame = samps_per_frame
        if samples_per_frame is not None:
            self.samples_per_frame = samples_per_frame
        self.skew = skew
        self.byte_offset = byte_offset
        self.adc_gain = adc_gain
        self.baseline = baseline
        self.units = units
        self.adc_res = adc_res
        self.adc_zero = adc_zero
        self.init_value = init_value
        self.checksum = checksum
        self.block_size = block_size
        self.source_segments = source_segments
        # The skew already applied to the signals when they were read, if any
        self._applied_skew = None
        # The source skew retained when a read leaves the samples unaligned.
        self._read_skew = None
        # A selected raw read may omit samples needed at its skewed tail.
        self._incomplete_skew_tail = False

    @property
    def physical_signals(self):
        """Return the uniform physical values, also available as ``p_signal``."""
        return self.p_signal

    @physical_signals.setter
    def physical_signals(self, value):
        self.p_signal = _validated_signal_alias(
            value, "physical_signals", expanded=False, kind="physical"
        )

    @property
    def digital_signals(self):
        """Return the uniform digital values, also available as ``d_signal``."""
        return self.d_signal

    @digital_signals.setter
    def digital_signals(self, value):
        self.d_signal = _validated_signal_alias(
            value, "digital_signals", expanded=False, kind="digital"
        )

    @property
    def expanded_physical_signals(self):
        """Return expanded physical values, also available as ``e_p_signal``."""
        return self.e_p_signal

    @expanded_physical_signals.setter
    def expanded_physical_signals(self, value):
        self.e_p_signal = _validated_signal_alias(
            value, "expanded_physical_signals", expanded=True, kind="physical"
        )

    @property
    def expanded_digital_signals(self):
        """Return expanded digital values, also available as ``e_d_signal``."""
        return self.e_d_signal

    @expanded_digital_signals.setter
    def expanded_digital_signals(self, value):
        self.e_d_signal = _validated_signal_alias(
            value, "expanded_digital_signals", expanded=True, kind="digital"
        )

    @property
    def formats(self):
        """Return the per-channel storage formats, also available as ``fmt``."""
        return self.fmt

    @formats.setter
    def formats(self, value):
        if value is not None:
            if not isinstance(value, list):
                raise TypeError("formats must be a list of WFDB format codes or None")
            for channel, fmt in enumerate(value):
                if not isinstance(fmt, str):
                    raise TypeError(f"formats[{channel}] must be a string format code")
                if fmt != "0" and fmt not in _signal.DAT_FMTS:
                    raise ValueError(
                        f"formats[{channel}] must be a known WFDB format code"
                    )
        self.fmt = value

    @property
    def samples_per_frame(self):
        """Return the per-channel header list as ``samps_per_frame`` does."""
        return self.samps_per_frame

    @samples_per_frame.setter
    def samples_per_frame(self, value):
        if value is not None:
            if not isinstance(value, list):
                raise TypeError("samples_per_frame must be a list of positive integers")
            for channel, item in enumerate(value):
                _positive_samples_per_frame(item, channel)
        self.samps_per_frame = value

    @property
    def metadata(self) -> RecordMetadata:
        """Return an immutable snapshot of this Record's current logical data.

        The snapshot reflects edits to the Record's mutable attributes and
        describes the returned view after range or channel selection. Frame
        and channel counts come from ``sig_len`` and ``n_sig``. It does not
        treat current storage fields as source provenance. The grouped
        ``channels`` view contains the current logical and storage fields;
        ``source_header`` describes the original file.
        """
        return _from_record(self)

    def _declare_signal_alignment(self, alignment: str, field: str) -> None:
        """Set temporary skew provenance for one selected write.

        This method does not move or convert samples. Use it after replacing
        a loaded signal array with values whose alignment differs from
        the original read. ``"aligned"`` means skew has already been applied;
        ``"raw"`` means the values retain the skew declared in ``skew``.
        A shortened source selection declared raw may still lack the tail
        samples needed to write that skew and will be rejected by the writer.
        A raw declaration after a pickled read is rejected because the source
        selection needed for that check is no longer available.

        Parameters
        ----------
        alignment : {"aligned", "raw"}
            How the currently loaded signal values relate to ``skew``.
        field : str
            The signal array selected for writing.

        """
        if alignment not in ("aligned", "raw"):
            raise ValueError("alignment must be 'aligned' or 'raw'")
        if field not in ("p_signal", "d_signal", "e_p_signal", "e_d_signal"):
            raise ValueError("A loaded signal form is required")
        if getattr(self, field) is None:
            raise ValueError(f"{field} is not loaded")
        if self.skew is None or not any(self.skew):
            return

        source_skew = (
            self._applied_skew if self._applied_skew is not None else self._read_skew
        )
        if source_skew is None:
            source_skew = self.skew

        if alignment == "aligned":
            self._applied_skew = list(source_skew)
            self._read_skew = None
            self._incomplete_skew_tail = False
        else:
            source = getattr(self, "_read_source", None)
            if source is None and (
                self._applied_skew is not None or self._read_skew is not None
            ):
                raise ValueError(
                    "Cannot declare raw alignment after source read details were "
                    "discarded; reread with raw signal alignment."
                )
            incomplete_tail = self._incomplete_skew_tail
            if source is not None:
                source_length = source.header.record_fields.sig_len
                values = getattr(self, field)
                if field in ("p_signal", "d_signal"):
                    if not isinstance(values, np.ndarray) or values.ndim != 2:
                        raise ValueError("Uniform signal values must be a 2D array")
                    loaded_frames = values.shape[0]
                else:
                    spf = self.samps_per_frame
                    if spf is None or len(spf) != len(values):
                        raise ValueError("Expanded values need samples_per_frame")
                    frame_counts = []
                    for channel_values, channel_spf in zip(values, spf):
                        count = 1 if channel_spf is None else channel_spf
                        if not isinstance(count, (int, np.integer)) or count < 1:
                            raise ValueError("samples_per_frame must be positive")
                        frame_counts.append(len(channel_values) // count)
                    loaded_frames = min(frame_counts)
                incomplete_tail = (
                    source_length is None
                    or source.start + loaded_frames < source_length
                )
            self._applied_skew = None
            self._read_skew = tuple(source_skew)
            self._incomplete_skew_tail = incomplete_tail

    # Equal comparison operator for objects of this type
    def __eq__(self, other, verbose=False):
        """Equal comparison operator for objects of this type.

        Parameters
        ----------
        other : object
            The object that is being compared to self.
        verbose : bool, optional
            Whether to print details about equality (True) or not (False).

        Returns
        -------
        bool
            Determines if the objects are equal (True) or not equal (False).

        """
        if not isinstance(other, Record):
            return False

        # Read provenance does not affect whether record contents are equal.
        read_metadata = {
            "_applied_skew",
            "_read_skew",
            "_incomplete_skew_tail",
            "source_segments",
            "_read_source",
        }
        att1 = {k: v for k, v in self.__dict__.items() if k not in read_metadata}
        att2 = {k: v for k, v in other.__dict__.items() if k not in read_metadata}

        if set(att1.keys()) != set(att2.keys()):
            if verbose:
                print("Attributes members mismatch.")
            return False

        for k in att1.keys():
            v1 = att1[k]
            v2 = att2[k]

            if type(v1) != type(v2):
                if verbose:
                    print("Mismatch in attribute: %s" % k, v1, v2)
                return False

            if isinstance(v1, np.ndarray):
                # Necessary for nans
                try:
                    np.testing.assert_array_equal(v1, v2)
                except AssertionError:
                    if verbose:
                        print("Mismatch in attribute: %s" % k, v1, v2)
                    return False
            elif isinstance(v1, list) and any(isinstance(e, np.ndarray) for e in v1):
                if len(v1) != len(v2) or not all(isinstance(e, np.ndarray) for e in v2):
                    if verbose:
                        print("Mismatch in attribute: %s" % k, v1, v2)
                    return False
                try:
                    for e1, e2 in zip(v1, v2):
                        np.testing.assert_array_equal(e1, e2)
                except AssertionError:
                    if verbose:
                        print("Mismatch in attribute: %s" % k, v1, v2)
                    return False
            else:
                if v1 != v2:
                    if verbose:
                        print("Mismatch in attribute: %s" % k, v1, v2)
                    return False

        return True

    def write(
        self,
        path: str | os.PathLike[str],
        *,
        kind: str | None = None,
        layout: str | None = None,
        signal_alignment: str | None = None,
        header_encoding: str = "classic",
    ) -> None:
        """Write this record's current signal values to a destination path.

        This uses :func:`write_record` and leaves this object unchanged. A
        local record stem, supported cloud URI, or local ``.wfdb`` archive
        path may be used. If several signal forms are loaded, select one with
        ``kind`` and/or ``layout``. The legacy ``wrsamp`` method remains
        available.

        Parameters
        ----------
        path : str or os.PathLike
            Destination record stem or local ``.wfdb`` archive path.
        kind : {"physical", "digital"}, optional
            Signal kind to write when needed to select a loaded form.
        layout : {"uniform", "expanded"}, optional
            Signal layout to write when needed to select a loaded form.
        signal_alignment : {"aligned", "raw"}, optional
            Alignment of the selected values. Required when any channel has
            nonzero skew. This does not shift samples. Either value has no
            effect when the record has no skew.
        header_encoding : {"classic", "json"}, optional
            The encoding of the header file, as for ``write_record``.

        Returns
        -------
        None

        """
        write_record(
            path,
            self,
            kind=kind,
            layout=layout,
            signal_alignment=signal_alignment,
            header_encoding=header_encoding,
        )

    @deprecated_legacy_name("Record.wrsamp", "Record.write")
    def wrsamp(
        self,
        expanded=False,
        write_dir="",
        wfdb_archive=None,
        header_encoding="classic",
    ):
        """Write a WFDB header file and any associated dat files from this object.

        With ``expanded=False``, an existing ``d_signal`` is written. If it is
        absent, ``p_signal`` is converted to digital values for writing. With
        ``expanded=True``, the same rule applies to ``e_d_signal`` and
        ``e_p_signal``. If both forms are present, changing physical values
        does not update the digital values that will be written. Call
        ``set_d_features(do_adc=True, expanded=expanded)`` to refresh them.
        The selected array must have the same channel count as `n_sig` and
        retained per-channel header fields. Mismatches are reported before
        conversion or writing any files.

        If the signals were read with their skew applied, they are already
        aligned, so the header is written without skew. Read the record with
        `ignore_skew=True` to write the signals and their skew as stored. The
        `skew` attribute is not changed. Assigning a new nonzero skew to an
        already aligned channel raises ``ValueError`` before writing files;
        the loaded values do not contain samples for that new skew.
        Replacement signal arrays are assumed to have the same alignment as
        the loaded values. For example, filtering or trimming aligned values
        preserves their alignment. For replacement raw values with source
        skew, use ``Record.write(..., signal_alignment="raw")``. To write raw
        unaligned values with their source skew, start from
        a read with ``ignore_skew=True``. Such a read
        can preserve its original skew, but cannot assign a different nonzero
        skew without supplying additional samples. After manually removing
        channels, retained skew values must follow their original order; use
        ``rdrecord(..., channels=[...])`` for explicit selection.
        A read with ``ignore_skew=True`` that stops before the source record's
        end cannot be written with nonzero skew because its arrays omit the
        tail samples needed to preserve alignment. Read the full record or
        clear skew before writing that selected view.

        The header file is named after `record_name`, and the signal files are
        named by `file_name`. A record that was read keeps the signal file
        names of the original, so to save a copy under a new name, change
        both, or the copy's signals are written to the original's files. A
        warning is given when writing would replace an existing signal file
        that is not listed by this record's own header in `write_dir`.

        Records flattened from multi-segment records are prepared for writing
        on a copy, leaving this object unchanged. Channels without a known
        format, or with incompatible formats sharing a file, use format 32.
        Existing digital values remain authoritative when this changes the
        format; physical values are used to calculate calibration only when
        digital values are absent. This can increase the output file size.
        Missing samples use that format's digital missing marker; channels
        with no samples have placeholder gain and baseline values. If the
        source segments have conflicting units, set `units` explicitly first.

        Parameters
        ----------
        expanded : bool, optional
            Whether to write the expanded signal (e_d_signal) instead
            of the uniform signal (d_signal).
        write_dir : str, optional
            The local directory or cloud URI in which to write the files.
        wfdb_archive : str, os.PathLike or WFDBArchive, optional
            Write the record into a .wfdb archive instead of writing separate
            files to `write_dir`. A path creates a new archive, replacing any
            existing archive at that path. A relative path is relative to
            `write_dir`. A WFDBArchive must be opened in write mode, and is left
            open.
        header_encoding : {"classic", "json"}, optional
            The encoding of the header file.

        Returns
        -------
        N/A

        Examples
        --------
        Save a copy of record 100 as record '100_copy':

        >>> import wfdb
        >>> record = wfdb.rdrecord('100', pn_dir='mitdb', sampto=1000,
        ...                        physical=False)
        >>> record.record_name = '100_copy'
        >>> record.file_name = ['100_copy.dat'] * record.n_sig
        >>> record.wrsamp()

        """
        check_cloud_write(write_dir, wfdb_archive)
        _header._check_header_encoding(header_encoding)
        if self.n_sig is None:
            raise ValueError(
                "n_sig must be set before calling Record.wrsamp(); "
                "write_record(path, record) can infer it from loaded signals"
            )
        field = "e_d_signal" if expanded else "d_signal"
        if getattr(self, field) is None:
            field = "e_p_signal" if expanded else "p_signal"
        if getattr(self, field) is not None:
            _snapshot_record_write_channels(
                self,
                field,
                "expanded" if expanded else "uniform",
                ignored_fields=("checksum",),
            )
        skew_to_write = _skew_for_write(self)
        if is_cloud_path(write_dir):
            if self.n_sig and self.file_name:
                self._warn_about_replacing_other_files(write_dir)
            with staged_cloud_write(write_dir, self.record_name + ".hea") as staging:
                self.wrsamp(
                    expanded=expanded,
                    write_dir=staging,
                    header_encoding=header_encoding,
                )
            return

        if getattr(self, "source_segments", None) is not None:
            writable = copy.copy(self)
            for field, value in vars(self).items():
                if isinstance(value, list):
                    setattr(writable, field, value.copy())
            writable.source_segments = None
            writable._prepare_flattened_write(expanded)
            if not expanded and writable.d_signal is None:
                writable.d_signal = writable.adc()
            elif expanded and writable.e_d_signal is None:
                writable.e_d_signal = writable.adc(expanded=True)
            writable.set_d_features(expanded=expanded)
            writable.set_defaults()
            writable.wrsamp(
                expanded=expanded,
                write_dir=write_dir,
                wfdb_archive=wfdb_archive,
                header_encoding=header_encoding,
            )
            return

        if self.fmt is not None:
            unsupported = sorted(
                (
                    fmt
                    for fmt in set(self.fmt)
                    if fmt is not None
                    and fmt != "0"
                    and fmt not in _signal.WRITABLE_FMTS
                ),
                key=str,
            )
            if unsupported:
                raise ValueError(
                    "This library currently only supports writing the "
                    "following formats: "
                    + ", ".join(_signal.WRITABLE_FMTS)
                    + " (unsupported: "
                    + ", ".join(map(str, unsupported))
                    + ")"
                )

        converted = None
        if not expanded and self.d_signal is None and self.p_signal is not None:
            self.d_signal = self.adc()
            converted = "d_signal"
        elif expanded and self.e_d_signal is None and self.e_p_signal is not None:
            self.e_d_signal = self.adc(expanded=True)
            converted = "e_d_signal"

        skew = self.skew
        self.skew = skew_to_write

        try:
            _write_prepared_files(
                self, expanded, write_dir, wfdb_archive, header_encoding
            )
        finally:
            self.skew = skew
            if converted:
                setattr(self, converted, None)

    def _prepare_flattened_write(self, expanded):
        """Complete write metadata for a record flattened from a MultiRecord."""
        _apply_flattened_write_fields(self, expanded)

    def _warn_about_replacing_other_files(self, write_dir):
        """Warn if writing would replace signal files of another record.

        A signal file that already exists is this record's own if the
        record's header in `write_dir` lists it, as when a record is written
        again. Otherwise it belongs to another record, as when a record that
        was read is given a new `record_name` but keeps the original's
        `file_name`.

        Parameters
        ----------
        write_dir : str
            The directory in which the files are to be written.

        Returns
        -------
        N/A

        """
        _warn_about_replacing_other_files(self.record_name, self.file_name, write_dir)

    def _arrange_fields(self, channels, sampfrom, smooth_frames):
        """Arrange/edit object fields to reflect user channel and/or signal range input.

        Parameters
        ----------
        channels : list
            List of channel numbers specified.
        sampfrom : int
            Starting sample number read.
        smooth_frames : bool
            Whether to convert the expanded signal array (e_d_signal) into
            a smooth signal array (d_signal).

        Returns
        -------
        N/A

        """
        # Rearrange signal specification fields.
        _select_signal_field_lists(self, channels)

        # Expanded signals - multiple samples per frame.
        if not smooth_frames:
            # Checksum and init_value to be updated if present
            # unless the whole signal length was input
            if self.sig_len != int(len(self.e_d_signal[0]) / self.samps_per_frame[0]):
                self.checksum = self.calc_checksum(True)
                self.init_value = [s[0] for s in self.e_d_signal]

            self.n_sig = len(channels)
            self.sig_len = int(len(self.e_d_signal[0]) / self.samps_per_frame[0])

        # MxN numpy array d_signal
        else:
            self.d_signal = self.smooth_frames("digital")
            self.e_d_signal = None

            # Checksum and init_value to be updated if present
            # unless the whole signal length was input
            if self.sig_len != self.d_signal.shape[0]:
                if self.checksum is not None:
                    self.checksum = self.calc_checksum()
                if self.init_value is not None:
                    ival = list(self.d_signal[0, :])
                    self.init_value = [int(i) for i in ival]

            # Update record specification parameters
            # Important that these get updated after^^
            self.n_sig = len(channels)
            self.sig_len = self.d_signal.shape[0]

        # Adjust date and time if necessary
        self._adjust_datetime(sampfrom=sampfrom)

    def to_dataframe(self) -> pd.DataFrame:
        """Create a dataframe containing the data from this record.

        When several arrays are present, the first available of ``p_signal``,
        ``d_signal``, ``e_p_signal``, and ``e_d_signal`` is used. Expanded
        arrays can form a DataFrame only when all channels have equal lengths.

        Returns
        -------
        pandas.DataFrame
            A dataframe, with sig_name in the columns. The index is a
            DatetimeIndex if both base_date and base_time were set,
            otherwise a TimedeltaIndex. Each timestamp is rounded to the
            nearest nanosecond.

        """
        index = _sample_time_index(self.fs, 0, self.sig_len, self.base_datetime)

        if self.p_signal is not None:
            data = self.p_signal
        elif self.d_signal is not None:
            data = self.d_signal
        elif self.e_p_signal is not None:
            data = np.array(self.e_p_signal).T
        elif self.e_d_signal is not None:
            data = np.array(self.e_d_signal).T
        else:
            raise ValueError("No signal in record.")

        return pd.DataFrame(data=data, index=index, columns=self.sig_name)


def _digital_dataframe(values, index, names, missing_mask):
    """Represent digital samples as nullable integer DataFrame columns."""
    columns = [values[:, channel] for channel in range(values.shape[1])]
    if len(columns) != len(names):
        raise ValueError("Signal values and names must have the same channel count")
    if any(len(column) != len(index) for column in columns):
        raise ValueError("Digital signals must have one sample per DataFrame row")

    arrays = {}
    for channel, column in enumerate(columns):
        data = np.asarray(column)
        if missing_mask is np.ma.nomask:
            mask = np.ma.nomask
        else:
            mask = missing_mask[:, channel]
        kind = "UInt" if data.dtype.kind == "u" else "Int"
        dtype = pd.api.types.pandas_dtype(f"{kind}{data.dtype.itemsize * 8}")
        arrays[channel] = dtype.construct_array_type()(
            data.copy(), np.broadcast_to(mask, data.shape).copy()
        )

    frame = pd.DataFrame(arrays, index=index)
    frame.columns = names
    return frame


def _sample_time_index(fs, sampfrom, sampto, base_datetime, record_end=None):
    """Build an index from absolute sample positions without time drift.

    Dates use nanoseconds when every sample time up to `record_end` (by
    default `sampto`) fits, and microseconds otherwise. Nanosecond timestamps
    only cover 1677 to 2262, but de-identified records can use shifted dates
    outside that range. Passing the same `record_end` for every chunk of a
    record gives the chunks the same unit.
    """
    if base_datetime is None:
        return _sample_offsets(fs, sampfrom, sampto, "ns")
    last = (sampto if record_end is None else record_end) - 1
    end = base_datetime + datetime.timedelta(seconds=max(last, 0) / fs)
    fits_ns = _NANOSECOND_MIN <= base_datetime and end <= _NANOSECOND_MAX
    unit = "ns" if fits_ns else "us"
    return pd.Timestamp(base_datetime).as_unit(unit) + _sample_offsets(
        fs, sampfrom, sampto, unit
    )


# The nanosecond timestamp range, rounded inwards to whole microseconds.
_NANOSECOND_MIN = pd.Timestamp.min.ceil("us").to_pydatetime()
_NANOSECOND_MAX = pd.Timestamp.max.floor("us").to_pydatetime()


def _sample_offsets(fs, sampfrom, sampto, unit):
    """Return sample times since the record start, rounded to `unit`."""
    offsets = np.arange(sampfrom, sampto, dtype=np.float64)
    offsets *= {"ns": 1e9, "us": 1e6}[unit] / fs
    rounded = np.empty(sampto - sampfrom, dtype=np.int64)
    np.rint(offsets, out=rounded, casting="unsafe")
    return pd.to_timedelta(rounded, unit=unit).as_unit(unit)


def _move_files_into_place(source_dir, target_dir):
    """Move every file in a directory into another directory, all or none.

    A file that replaces an existing file gets that file's permissions. If a
    move fails, the files that were already moved are removed and the files
    they replaced are restored, before the error is raised again, so that
    `target_dir` is left as it was.

    Parameters
    ----------
    source_dir : str
        The directory of the files to move. The files that are replaced are
        kept in a folder in it until all the files have been moved.
    target_dir : str
        The directory to move the files into, on the same file system.

    Returns
    -------
    N/A

    """
    names = sorted(os.listdir(source_dir))
    replaced_dir = os.path.join(source_dir, ".replaced")
    os.mkdir(replaced_dir)
    moved = []
    replaced = []
    try:
        for name in names:
            new_file = os.path.join(source_dir, name)
            target = os.path.join(target_dir, name)
            if os.path.lexists(target):
                shutil.copymode(target, new_file)
                os.replace(target, os.path.join(replaced_dir, name))
                replaced.append(name)
            os.replace(new_file, target)
            moved.append(name)
    except BaseException:
        for name in moved:
            os.remove(os.path.join(target_dir, name))
        for name in replaced:
            os.replace(os.path.join(replaced_dir, name), os.path.join(target_dir, name))
        raise


class MultiRecord(BaseRecord, _header.MultiHeaderMixin):
    """The class representing multi-segment WFDB records.

    MultiRecord objects can be created using the initializer, or by reading a
    multi-segment WFDB record using 'rdrecord' with the `m2s` (multi to single)
    input parameter set to False.

    The attributes of the MultiRecord object give information about the entire
    record as specified by the WFDB specification:
    https://github.com/wfdb/wfdb-spec/blob/v2.0.0/spec/encodings/header-files.md

    In addition, the `segments` parameter is a list of Record objects
    representing each individual segment, or None representing empty segments,
    of the entire multi-segment record.

    Notably, this class has no attribute representing the signals as a whole.
    The 'multi_to_single' instance method can be called on MultiRecord objects
    to return a single segment representation of the record as a Record object.
    The resulting Record object will have its 'p_signal' field set.

    Attributes
    ----------
    segments : list, optional
        The segments to be read.
    layout : str, optional
        Whether the record will be 'fixed' or 'variable'.
    record_name : str, optional
        The name of the WFDB record to be read, without any file
        extensions. If the argument contains any path delimiter
        characters, the argument will be interpreted as PATH/BASE_RECORD.
        Both relative and absolute paths are accepted. If `pn_dir` is set,
        the files are read from PhysioNet, and folders in the database may be
        given in `record_name`, in `pn_dir`, or split between them. Otherwise,
        files are searched for locally, or when `record_name` is a
        supported cloud URI, they are read directly from cloud storage
        via `fsspec`. Supported URIs: `s3://`, `gs://`, `az://`,
        `azureml://`, `memory://`, `physionet://`. Other than for `memory://`
        and `physionet://`, install the appropriate `fsspec` backend (e.g.,
        `s3fs`, `gcsfs`, `adlfs`). `physionet://` URIs read from PhysioNet,
        including restricted databases after `physionet login`.
    n_sig : int, optional
        Declared number of signal channels.
    n_signals : int, optional
        Readable alias for ``n_sig``.
    fs : int, float, optional
        The sampling frequency of the record.
    counter_freq : float, optional
        The frequency used to start counting.
    base_counter : float, optional
        The counter used at the start of the file.
    sig_len : int, optional
        The total number of base sample frames across the segments.
    n_frames : int, optional
        Readable alias for ``sig_len``.
    base_time : datetime.time, optional
        The time of day at the beginning of the record.
    base_date : datetime.date, optional
        The date at the beginning of the record.
    base_datetime : datetime.datetime, optional
        The date and time at the beginning of the record, equivalent to
        `datetime.combine(base_date, base_time)`.
    seg_name : list of str, optional
        The name of each segment.
    seg_len : list of int, optional
        The length of each segment.
    comments : list, optional
        A list of string comments to be written to the header file.
    sig_name : list of str, optional
        A list of strings giving the signal name of each signal channel.
    signal_names : list of str, optional
        Readable alias for ``sig_name``.
    sig_segments : list, optional
        The signal segments to be read.

    Examples
    --------
    >>> import wfdb
    >>> record_m = wfdb.MultiRecord(record_name='rm', fs=50, n_sig=1,
    ...                             sig_len=100, seg_name=['rm_1'],
    ...                             seg_len=[100])

    """

    def __init__(
        self,
        segments=None,
        layout=None,
        record_name=None,
        n_sig=None,
        fs=None,
        counter_freq=None,
        base_counter=None,
        sig_len=None,
        base_time=None,
        base_date=None,
        base_datetime=None,
        seg_name=None,
        seg_len=None,
        comments=None,
        sig_name=None,
        sig_segments=None,
        *,
        signal_names=None,
        n_signals=None,
        n_frames=None,
    ):
        super().__init__(
            record_name=record_name,
            n_sig=n_sig,
            fs=fs,
            counter_freq=counter_freq,
            base_counter=base_counter,
            sig_len=sig_len,
            base_time=base_time,
            base_date=base_date,
            base_datetime=base_datetime,
            comments=comments,
            sig_name=sig_name,
            signal_names=signal_names,
            n_signals=n_signals,
            n_frames=n_frames,
        )

        self.layout = layout
        self.segments = segments
        self.seg_name = seg_name
        self.seg_len = seg_len
        self.sig_segments = sig_segments

        if segments:
            self.n_seg = len(segments)
            if not seg_len:
                self.seg_len = [segment.sig_len for segment in segments]

    @property
    def segment_views(self) -> tuple[SegmentView, ...] | None:
        """Return descriptors for the current preserved segment sequence.

        Each descriptor gives a segment's name, kind, and frame range in this
        ``MultiRecord``. The first segment is a layout header when the record
        has variable layout; if layout is unknown, a zero-length first
        segment is treated as a layout header. ``"~"`` denotes a gap. A data
        segment remains kind ``"data"`` even when ``segments[index]`` is
        ``None`` because no selected channel was loaded. The result is a
        snapshot derived from ``seg_name`` and
        ``seg_len`` and does not read files. It is ``None`` if those lists are
        absent or temporarily inconsistent during an edit, so property access
        remains safe for inspection tools. Check for ``None`` before iterating
        when working with manually constructed records.
        """
        names, lengths = self.seg_name, self.seg_len
        if names is None or lengths is None:
            return None
        if isinstance(names, (str, bytes)):
            return None
        try:
            if len(names) != len(lengths):
                return None
            views = []
            start = 0
            for index, (name, raw_length) in enumerate(zip(names, lengths)):
                length = operator.index(raw_length)
                if not isinstance(name, str) or isinstance(raw_length, bool):
                    return None
                if length < 0:
                    return None
                if name == "~":
                    kind = "gap"
                elif index == 0 and (
                    self.layout == "variable" or (self.layout is None and length == 0)
                ):
                    kind = "layout"
                else:
                    kind = "data"
                stop = start + length
                views.append(SegmentView(index, name, start, stop, kind))
                start = stop
        except (TypeError, ValueError):
            return None
        return tuple(views)

    def wrsamp(
        self,
        expanded=False,
        write_dir="",
        wfdb_archive=None,
        header_encoding="classic",
    ):
        """Write a multi-segment header and the headers and dat files of its segments.

        Without `wfdb_archive`, the files are written into a temporary folder
        in `write_dir`, and moved into `write_dir` once every segment has been
        written. If an error occurs, no files are left in `write_dir`, and any
        files that were being replaced are restored. The files are moved one
        at a time, so a program reading them meanwhile, or a crash while they
        are moved, can still see a mix of old and new files.

        With `wfdb_archive`, the main header and the header and signal files
        of every segment are written into one .wfdb archive (see
        :ref:`wfdb-archives`), and no other files are written. The main
        header of an archive must be named after the archive, so the archive
        for record 'v102s' must be named 'v102s.wfdb'. To use another name,
        change `record_name` first. The archive is built in a temporary file
        and replaces any existing archive only once it is complete, so if an
        error occurs, an existing archive is left unchanged.

        Parameters
        ----------
        expanded : bool, optional
            Whether to write each segment's expanded signal (`e_d_signal`)
            instead of the uniform signal (`d_signal`). This flag is passed
            through to each segment's `Record.wrsamp()` call.
        write_dir : str, optional
            The local directory or cloud URI in which to write the files.
        wfdb_archive : str, os.PathLike or WFDBArchive, optional
            Write the record, including all its segments, into a .wfdb
            archive instead of writing separate files to `write_dir`. A
            path creates a new archive, replacing any existing archive at
            that path. A relative path is relative to `write_dir`, and the
            .wfdb extension is added if it is missing. The file name, without
            the extension, must be `record_name`. Archives can only be
            written to local paths.

            To add other files to the archive, such as annotation files,
            pass a `wfdb.io.archive.WFDBArchive` opened in write mode
            instead. It is left open, and the archive is saved when it is
            closed.
        header_encoding : {"classic", "json"}, optional
            The encoding of every header file written.

        Returns
        -------
        N/A

        Examples
        --------
        Write the multi-segment record 'v102s' into the archive 'v102s.wfdb',
        and read it back:

        >>> import wfdb
        >>> record = wfdb.rdrecord('sample-data/multi-segment/fixed1/v102s',
        ...                        m2s=False)
        >>> record.wrsamp(wfdb_archive='v102s.wfdb')
        >>> record = wfdb.rdrecord('v102s.wfdb', m2s=False)

        Write the record and an annotation file into the same archive:

        >>> from wfdb.io.archive import WFDBArchive
        >>> with WFDBArchive('v102s.wfdb', mode='w') as archive:
        ...     record.wrsamp(wfdb_archive=archive)
        ...     archive.add_file('v102s.atr')

        """
        check_cloud_write(write_dir, wfdb_archive)
        _header._check_header_encoding(header_encoding)
        if is_cloud_path(write_dir):
            with staged_cloud_write(write_dir, self.record_name + ".hea") as staging:
                self.wrsamp(
                    expanded=expanded,
                    write_dir=staging,
                    header_encoding=header_encoding,
                )
            return

        # Validate the segments before writing anything.
        self._check_segment_cohesion()
        self._check_segment_signals(expanded)

        if wfdb_archive is not None:
            # An archive opened from a path is discarded if writing fails
            with archive_for_writing(wfdb_archive, write_dir) as archive:
                self._write_segments(expanded, write_dir, archive, header_encoding)
            return

        # Write the files into a temporary directory first, and move them into
        # write_dir only once every segment has been written, so that a segment
        # that cannot be written leaves no partly written record behind.
        # (in write_dir itself, so that the files can be moved, not copied)
        with tempfile.TemporaryDirectory(
            dir=write_dir or os.curdir, prefix=".wfdb-"
        ) as staging:
            self._write_segments(expanded, staging, None, header_encoding)
            _move_files_into_place(staging, write_dir or os.curdir)

    def _write_segments(
        self, expanded, write_dir, wfdb_archive, header_encoding="classic"
    ):
        """Write the multi-segment header, and the files of each segment.

        Parameters
        ----------
        expanded : bool
            Whether to write each segment's expanded signal.
        write_dir : str
            The directory in which to write the files.
        wfdb_archive : WFDBArchive or None
            The archive to write the files into, if any.
        header_encoding : {"classic", "json"}, optional
            The encoding of the header files.

        Returns
        -------
        N/A

        """
        # Perform field validity and cohesion checks, and write the header file.
        self.wrheader(
            write_dir=write_dir,
            wfdb_archive=wfdb_archive,
            header_encoding=header_encoding,
        )
        # Perform record validity and cohesion checks, and write the associated
        # segments. Empty segments ('~') have no files.
        for seg in self.segments:
            if seg is not None:
                seg.wrsamp(
                    expanded=expanded,
                    write_dir=write_dir,
                    wfdb_archive=wfdb_archive,
                    header_encoding=header_encoding,
                )

    def _check_segment_signals(self, expanded):
        """Check that each segment has the signal that is to be written.

        Parameters
        ----------
        expanded : bool
            Whether each segment's expanded signal is to be written.

        Returns
        -------
        N/A

        """
        for seg_num, segment in enumerate(self.segments):
            # Empty segments, and the layout header of a variable layout
            # record, have no signal files
            if segment is None or (
                segment.file_name is not None
                and all(f == "~" for f in segment.file_name)
            ):
                continue
            name = f"Segment {seg_num} ({segment.record_name})"
            if expanded:
                if segment.e_d_signal is None and segment.e_p_signal is None:
                    raise ValueError(
                        f"{name} has no expanded signal (e_d_signal or e_p_signal) "
                        "to write with expanded=True"
                    )
                if segment.samps_per_frame is None:
                    raise ValueError(
                        f"{name} has no samps_per_frame, which is needed to "
                        "write its expanded signal"
                    )
            elif segment.d_signal is None and segment.p_signal is None:
                raise ValueError(
                    f"{name} has no signal (d_signal or p_signal) to write"
                )

    def _check_segment_cohesion(self):
        """Check the cohesion of the segments field with the other fields.

        Parameters
        ----------
        N/A

        Returns
        -------
        N/A

        """
        if self.n_seg != len(self.segments):
            raise ValueError("Length of segments must match the 'n_seg' field")

        if len(self.seg_len) != self.n_seg:
            raise ValueError("Length of seg_len must match the 'n_seg' field")

        if self.layout == "variable":
            # The zero-length layout header defines the master channel set.
            layout_segment = self.segments[0] if self.segments else None
            if layout_segment is not None and layout_segment.n_sig != self.n_sig:
                raise ValueError(
                    "n_sig (n_signals) must match the layout segment's channel count "
                    f"({layout_segment.n_sig})"
                )
        else:
            # Fixed-layout segments all use the master header's channels.
            for seg_num, segment in enumerate(self.segments):
                if segment is not None and segment.n_sig != self.n_sig:
                    raise ValueError(
                        "n_sig (n_signals) must match the channel count of fixed-layout "
                        f"segment {seg_num} ({segment.n_sig})"
                    )

        for seg_num, segment in enumerate(self.segments):
            # Empty segments ('~') have no Record to check
            if segment is None:
                continue

            # If segment 0 is a layout specification record, check that its file names
            # are all == '~''
            if seg_num == 0 and self.seg_len[0] == 0:
                for file_name in segment.file_name:
                    if file_name != "~":
                        raise ValueError(
                            "Layout specification records must have all file_names named '~'"
                        )

            # Sampling frequencies must all match the one in the master header
            if segment.fs != self.fs:
                raise ValueError(
                    "The 'fs' in each segment must match the overall record's 'fs'"
                )

            # Check the signal length of the segment against the corresponding seg_len
            # field
            if segment.sig_len != self.seg_len[seg_num]:
                raise ValueError(
                    f"The signal length of segment {seg_num} does not match the "
                    f"corresponding segment length"
                )

        # No need to check the sum of sig_lens from each segment object against sig_len
        # Already effectively done it when checking sum(seg_len) against sig_len

    def _required_segments(self, sampfrom, sampto):
        """Determine the segments and samples of a sample range in a record.

        The record is a multi-segment record.

        Parameters
        ----------
        sampfrom : int
            The starting sample number to read for each channel.
        sampto : int
            The sample number at which to stop reading for each channel.

        Returns
        -------
        seg_numbers : list
            List of segment numbers to read.
        readsamps : list
            List of sample numbers to be read.

        """
        # The starting segment with actual samples
        if self.layout == "fixed":
            startseg = 0
        else:
            startseg = 1

        # Cumulative sum of segment lengths (ignoring layout segment)
        cumsumlengths = list(np.cumsum(self.seg_len[startseg:]))
        # Get first segment
        seg_numbers = [[sampfrom < cs for cs in cumsumlengths].index(True)]
        # Get final segment
        if sampto == cumsumlengths[len(cumsumlengths) - 1]:
            seg_numbers.append(len(cumsumlengths) - 1)
        else:
            seg_numbers.append([sampto <= cs for cs in cumsumlengths].index(True))

        # Add 1 for variable layout records
        seg_numbers = list(np.add(seg_numbers, startseg))

        # Obtain the sampfrom and sampto to read for each segment
        if seg_numbers[1] == seg_numbers[0]:
            # Only one segment to read
            seg_numbers = [seg_numbers[0]]
            # The segment's first sample number relative to the entire record
            segstartsamp = sum(self.seg_len[0 : seg_numbers[0]])
            readsamps = [[sampfrom - segstartsamp, sampto - segstartsamp]]

        else:
            # More than one segment to read
            seg_numbers = list(range(seg_numbers[0], seg_numbers[1] + 1))
            readsamps = [[0, self.seg_len[s]] for s in seg_numbers]

            # Starting sample for first segment.
            readsamps[0][0] = (
                sampfrom - ([0] + cumsumlengths)[seg_numbers[0] - startseg]
            )

            # End sample for last segment
            readsamps[-1][1] = (
                sampto - ([0] + cumsumlengths)[seg_numbers[-1] - startseg]
            )

        return (seg_numbers, readsamps)

    def _required_channels(
        self,
        seg_numbers,
        channels,
        dir_name,
        pn_dir,
        wfdb_archive=None,
        header_cache=None,
    ):
        """Get the channel numbers to be read from each specified segment.

        The channel numbers are specified for the entire record.

        Parameters
        ----------
        seg_numbers : list
            List of segment numbers to read.
        channels : list
            The channel indices to read for the whole record. Same one
            specified by user input.
        dir_name : str
            The local directory location of the header file. This parameter
            is ignored if `pn_dir` is set.
        pn_dir : str
            Option used to stream data from Physionet. The Physionet
            database directory from which to find the required record files.
            eg. For record '100' in 'http://physionet.org/content/mitdb'
            pn_dir='mitdb'.
        wfdb_archive : WFDBArchive, optional
            The open .wfdb archive to read the segment headers from,
            instead of `dir_name` or `pn_dir`.

        Returns
        -------
        required_channels : list
            List of lists, containing channel indices to read for each
            desired segment.

        """
        # Fixed layout. All channels are the same.
        if self.layout == "fixed":
            required_channels = [channels] * len(seg_numbers)
        # Variable layout: figure out channels by matching record names
        else:
            required_channels = []
            # The overall layout signal names
            l_sig_names = self.segments[0].sig_name
            # The wanted signals
            w_sig_names = [l_sig_names[c] for c in channels]

            # For each segment
            for i in range(len(seg_numbers)):
                # Skip empty segments
                if self.seg_name[seg_numbers[i]] == "~":
                    required_channels.append([])
                else:
                    # Get the signal names of the current segment
                    s_sig_names = _read_record_header(
                        self.seg_name[seg_numbers[i]],
                        dir_name,
                        pn_dir,
                        wfdb_archive,
                        header_cache,
                    ).sig_name
                    required_channels.append(
                        _get_wanted_channels(w_sig_names, s_sig_names)
                    )

        return required_channels

    def _arrange_fields(self, segment_reads, channels, sampfrom=0, force_channels=True):
        """Arrange the fields to reflect user channel and/or signal range inputs.

        Updates layout specification header if necessary.

        Parameters
        ----------
        segment_reads : list of _SegmentReadSelection
            Segment numbers, source sample ranges, and channel selections.
        channels : list
            List of channel numbers specified
        sampfrom : int
            Starting sample read.
        force_channels : bool, optional
            Used when reading multi-segment variable layout records.
            Whether to update the layout specification record to match
            the input `channels` argument, or to omit channels in which
            no read segment contains the signals.

        Returns
        -------
        N/A

        """
        # Update seg_len values for relevant segments
        for selection in segment_reads:
            self.seg_len[selection.number] = selection.stop - selection.start

        first_seg = segment_reads[0].number
        last_seg = segment_reads[-1].number

        # Get rid of the segments and segment line parameters
        # outside the desired segment range
        if self.layout == "fixed":
            self.n_sig = len(channels)
            self.segments = self.segments[first_seg : last_seg + 1]
            self.seg_name = self.seg_name[first_seg : last_seg + 1]
            self.seg_len = self.seg_len[first_seg : last_seg + 1]
        else:
            self.segments = [self.segments[0]] + self.segments[first_seg : last_seg + 1]
            self.seg_name = [self.seg_name[0]] + self.seg_name[first_seg : last_seg + 1]
            self.seg_len = [self.seg_len[0]] + self.seg_len[first_seg : last_seg + 1]

            # Update the layout specification segment. At this point it
            # should match the full original header

            # Have to inspect existing channels of segments; requested
            # input channels will not be enough on its own because not
            # all signals may be present, depending on which section of
            # the signal was read.
            if not force_channels:
                # The desired signal names.
                desired_sig_names = [self.segments[0].sig_name[ch] for ch in channels]
                # Actual contained signal names of individual segments
                # contained_sig_names = [seg.sig_name for seg in self.segments[1:]]
                contained_sig_names = set(
                    [
                        name
                        for seg in self.segments[1:]
                        if seg is not None
                        for name in seg.sig_name
                    ]
                )
                # Remove non-present names. Keep the order.
                sig_name = [
                    name for name in desired_sig_names if name in contained_sig_names
                ]
                # Channel indices to keep for signal specification fields
                channels = [self.segments[0].sig_name.index(name) for name in sig_name]

            # Rearrange signal specification fields.
            _select_signal_field_lists(self.segments[0], channels)

            self.segments[0].n_sig = self.n_sig = len(channels)
            if self.n_sig == 0:
                print(
                    "No signals of the desired channels are contained in the specified sample range."
                )

        # Update record specification parameters
        self.sig_len = sum(
            selection.stop - selection.start for selection in segment_reads
        )
        self.n_seg = len(self.segments)
        self._adjust_datetime(sampfrom=sampfrom)

    def multi_to_single(self, physical, return_res=64, expanded=False):
        """Create a Record object from the MultiRecord object.

        All signal segments will be combined into the new object's `p_signal` or
        `d_signal` field. For digital format, the signals must have the same storage
        format, baseline, and adc_gain in all segments.

        Parameters
        ----------
        physical : bool
            Whether to convert the physical or digital signal.
        return_res : int, optional
            The return resolution of the `p_signal` field. Options are:
            64, 32, and 16.
        expanded : bool, optional
            If false, combine the sample data from `p_signal` or `d_signal`
            into a single two-dimensional array. If true, combine the
            sample data from `e_p_signal` or `e_d_signal` into a list of
            one-dimensional arrays.

        Returns
        -------
        record : WFDB Record
            The single segment record created.

        """
        # The fields to transfer to the new object
        fields = self.__dict__.copy()

        # Retain the original segment boundaries as read, before dropping the
        # multi-segment header fields. _arrange_fields has already clipped
        # seg_len to the requested sample window.
        source_segments = []
        start = 0
        names = self.seg_name
        if names is None:
            names = [
                segment.record_name if segment is not None else "~"
                for segment in self.segments
            ]
        for name, length in zip(names, self.seg_len):
            stop = start + int(length)
            if stop > start:
                source_segments.append(SourceSegment(name, start, stop))
            start = stop

        # Remove multirecord fields
        for attr in ["segments", "seg_name", "seg_len", "n_seg"]:
            del fields[attr]

        # Figure out single segment fields to set for the new Record
        if self.layout == "fixed":
            # Get the fields from the first segment
            for attr in [
                "fmt",
                "adc_gain",
                "baseline",
                "units",
                "sig_name",
                "samps_per_frame",
            ]:
                fields[attr] = getattr(self.segments[0], attr)
        else:
            # For variable layout records, inspect the segments for the
            # attribute values.

            # Coincidentally, if physical=False, figure out if this
            # conversion can be performed. All signals of the same name
            # must have the same fmt, gain, baseline, and units for all
            # segments.

            # For either physical or digital conversion, all signals
            # of the same name must have the same samps_per_frame,
            # which must match the value in the layout header.

            # The layout header should be updated at this point to
            # reflect channels. We can depend on it for sig_name and
            # samps_per_frame, but not for fmt, adc_gain, units, and
            # baseline.

            # These signal names will be the key
            signal_names = self.segments[0].sig_name
            n_sig = len(signal_names)

            # This will be the field dictionary to copy over.
            reference_fields = {
                "fmt": n_sig * [None],
                "adc_gain": n_sig * [None],
                "baseline": n_sig * [None],
                "units": n_sig * [None],
                "samps_per_frame": self.segments[0].samps_per_frame,
            }

            # For physical signals, mismatched fields will not be copied
            # over. For digital, mismatches will cause an exception.
            mismatched_fields = []
            for seg in self.segments[1:]:
                if seg is None:
                    continue
                # For each signal, check fmt, adc_gain, baseline, and
                # units of each signal
                for seg_ch in range(seg.n_sig):
                    sig_name = seg.sig_name[seg_ch]
                    # The overall channel
                    ch = signal_names.index(sig_name)

                    for field in reference_fields:
                        item_ch = getattr(seg, field)[seg_ch]
                        if reference_fields[field][ch] is None:
                            reference_fields[field][ch] = item_ch
                        # mismatch case
                        elif reference_fields[field][ch] != item_ch:
                            if field == "samps_per_frame":
                                expected = reference_fields[field][ch]
                                raise ValueError(
                                    f"Incorrect samples per frame "
                                    f"({item_ch} != {expected}) "
                                    f"for signal {signal_names[ch]} "
                                    f"in segment {seg.record_name} "
                                    f"of {self.record_name}"
                                )
                            elif physical:
                                mismatched_fields.append(field)
                            else:
                                raise ValueError(
                                    f"Cannot combine {self.record_name} as digital "
                                    f"values: channel {sig_name!r} has different "
                                    f"{field} across segments "
                                    f"({reference_fields[field][ch]!r} and "
                                    f"{item_ch!r}); use "
                                    'read_record(..., kind="digital") for a '
                                    "calibration-rescaled read."
                                )
            # Remove mismatched signal fields for physical signals
            for field in set(mismatched_fields):
                del reference_fields[field]
            # At this point, the fields should be set for all channels
            fields.update(reference_fields)
            fields["sig_name"] = signal_names

        # Figure out signal attribute to set, and its dtype.
        if physical:
            if expanded:
                sig_attr = "e_p_signal"
            else:
                sig_attr = "p_signal"
            # Figure out the largest required dtype
            dtype = _signal._np_dtype(return_res, discrete=False)
            nan_vals = np.array([self.n_sig * [np.nan]], dtype=dtype)
        else:
            if expanded:
                sig_attr = "e_d_signal"
            else:
                sig_attr = "d_signal"
            # Figure out the largest required dtype
            dtype = _signal._np_dtype(return_res, discrete=True)
            # A channel absent from every selected variable-layout segment has
            # no known format. Keep it as an all-missing channel using the
            # requested dtype's minimum value as its missing-sample marker.
            unknown_fmt_nan = np.iinfo(dtype).min
            nan_values = [
                _signal._digi_nan(fmt) if fmt is not None else unknown_fmt_nan
                for fmt in fields["fmt"]
            ]
            nan_vals = np.array([nan_values], dtype=dtype)

        samps_per_frame = fields["samps_per_frame"]

        # Initialize the full signal array
        if expanded:
            combined_signal = []
            for nan_val, spf in zip(nan_vals[0], samps_per_frame):
                combined_signal.append(np.repeat(nan_val, spf * self.sig_len))
        else:
            combined_signal = np.repeat(nan_vals, self.sig_len, axis=0)

        # Start and end samples in the overall array to place the
        # segment samples into
        start_samps = [0] + list(np.cumsum(self.seg_len)[0:-1])
        end_samps = list(np.cumsum(self.seg_len))

        if self.layout == "fixed":
            # Copy over the signals directly. Recall there are no
            # empty segments in fixed layout records.
            for i in range(self.n_seg):
                signals = getattr(self.segments[i], sig_attr)
                if expanded:
                    for ch in range(self.n_sig):
                        start = start_samps[i] * samps_per_frame[ch]
                        end = end_samps[i] * samps_per_frame[ch]
                        combined_signal[ch][start:end] = signals[ch]
                else:
                    start = start_samps[i]
                    end = end_samps[i]
                    combined_signal[start:end, :] = signals
        else:
            # Copy over the signals into the matching channels
            for i in range(1, self.n_seg):
                seg = self.segments[i]
                if seg is not None:
                    # Get the segment channels to copy over for each
                    # overall channel
                    segment_channels = _get_wanted_channels(
                        fields["sig_name"], seg.sig_name, pad=True
                    )
                    signals = getattr(seg, sig_attr)
                    for ch in range(self.n_sig):
                        # Copy over relevant signal
                        if segment_channels[ch] is not None:
                            if expanded:
                                signal = signals[segment_channels[ch]]
                                start = start_samps[i] * samps_per_frame[ch]
                                end = end_samps[i] * samps_per_frame[ch]
                                combined_signal[ch][start:end] = signal
                            else:
                                signal = signals[:, segment_channels[ch]]
                                start = start_samps[i]
                                end = end_samps[i]
                                combined_signal[start:end, ch] = signal

        # Create the single segment Record object and set attributes
        record = Record()
        for field in fields:
            setattr(record, field, fields[field])
        record.source_segments = source_segments
        _LoadedSignalValues(combined_signal, physical, expanded).set_on_record(record)

        # Use the signal to set record features
        if physical:
            record.set_p_features(expanded=expanded)
        else:
            record.set_d_features(expanded=expanded)

        return record


# ---------------------- Type Specifications ------------------------- #


# Allowed types of WFDB header fields, and also attributes defined in
# this library
ALLOWED_TYPES = dict(
    [
        (index, _header.FIELD_SPECS.loc[index, "allowed_types"])
        for index in _header.FIELD_SPECS.index
    ]
)
ALLOWED_TYPES.update(
    {
        "comments": (str,),
        "p_signal": (np.ndarray,),
        "d_signal": (np.ndarray,),
        "e_p_signal": (np.ndarray,),
        "e_d_signal": (np.ndarray,),
        "segments": (Record, type(None)),
    }
)

# Fields that must be lists
LIST_FIELDS = tuple(_header.SIGNAL_SPECS.index) + (
    "seg_name",
    "seg_len",
    "comments",
    "e_p_signal",
    "e_d_signal",
    "segments",
)


def _check_item_type(
    item, field_name, allowed_types, expect_list=False, required_channels="all"
):
    """Check the item's type against a set of allowed types.

    Vary the print message regarding whether the item can be None. Helper to
    `BaseRecord.check_field`.

    Parameters
    ----------
    item : any
        The item to check.
    field_name : str
        The field name.
    allowed_types : iterable
        Iterable of types the item is allowed to be.
    expect_list : bool, optional
        Whether the item is expected to be a list.
    required_channels : list, optional
        List of integers specifying which channels of the item must be
        present. May be set to 'all' to indicate all channels. Only used
        if `expect_list` is True, ie. item is a list, and its
        subelements are to be checked.

    Returns
    -------
    N/A

    Notes
    -----
    This is called by `check_field`, which determines whether the item
    should be a list or not. This function should generally not be
    called by the user directly.

    """
    if expect_list:
        if not isinstance(item, list):
            raise TypeError("Field `%s` must be a list." % field_name)

        # All channels of the field must be present.
        if required_channels == "all":
            required_channels = list(range(len(item)))

        for ch in range(len(item)):
            # Check whether the field may be None
            if ch in required_channels:
                allowed_types_ch = allowed_types
            else:
                allowed_types_ch = allowed_types + (type(None),)

            if not isinstance(item[ch], allowed_types_ch):
                raise TypeError(
                    "Channel %d of field `%s` must be one of the following types:"
                    % (ch, field_name),
                    allowed_types_ch,
                )
    else:
        if not isinstance(item, allowed_types):
            raise TypeError(
                "Field `%s` must be one of the following types:", allowed_types
            )


def check_np_array(item, field_name, ndim, parent_class, channel_num=None):
    """Check a numpy array's shape and dtype against required specifications.

    Parameters
    ----------
    item : ndarray
        The numpy array to check
    field_name : str
        The name of the field to check
    ndim : int
        The required number of dimensions
    parent_class : type
        The parent class of the dtype. ie. np.integer, np.floating.
    channel_num : int, optional
        If not None, indicates that the item passed in is a subelement
        of a list. Indicate this in the error message if triggered.

    Returns
    -------
    N/A

    """
    # Check shape
    if item.ndim != ndim:
        error_msg = "Field `%s` must have ndim == %d" % (field_name, ndim)
        if channel_num is not None:
            error_msg = ("Channel %d of f" % channel_num) + error_msg[1:]
        raise TypeError(error_msg)

    # Check dtype
    if not np.issubdtype(item.dtype, parent_class):
        error_msg = "Field `%s` must have a dtype that subclasses %s" % (
            field_name,
            parent_class,
        )
        if channel_num is not None:
            error_msg = ("Channel %d of f" % channel_num) + error_msg[1:]
        raise TypeError(error_msg)


# ------------------------- Reading Records --------------------------- #


def _resolve_pn_dir(record_name, pn_dir):
    """Find the PhysioNet directory and name of a record to read.

    Adds the latest version of the database to `pn_dir` if it has no version,
    and moves any folders in `record_name` to the end of `pn_dir`, so that
    reading "files/p1/100" with pn_dir="demo" reads "100" with
    pn_dir="demo/<latest version>/files/p1".

    Parameters
    ----------
    record_name : str
        The name of the record, which may start with folders in the database.
    pn_dir : str
        The PhysioNet database, with an optional version and folders.

    Returns
    -------
    record_name : str
        The name of the record, without folders.
    pn_dir : str
        The PhysioNet directory that holds the record.

    """
    _check_source_pn_dir(record_name, pn_dir)
    if any(pn_dir.startswith(proto) for proto in READ_URI_PROTOCOLS):
        raise ValueError(
            "Cloud paths should be passed under record_name, not under pn_dir"
        )
    if "." not in pn_dir:
        dir_list = pn_dir.split("/")
        pn_dir = posixpath.join(
            dir_list[0], download.get_version(dir_list[0]), *dir_list[1:]
        )
    folders, record_name = posixpath.split(record_name)
    if folders:
        pn_dir = posixpath.join(pn_dir, folders)
    return record_name, pn_dir


def _normalize_header_filename(path: str | os.PathLike[str]) -> str:
    """Accept a WFDB header filename as well as its record stem."""
    path = os.fspath(path)
    if path.endswith(".hea"):
        return path[:-4]
    if path.endswith(".dat"):
        raise ValueError("path must be a record stem or .hea file, not a .dat file")
    return path


def read_header(
    path: str | os.PathLike[str],
    *,
    segment: str | None = None,
) -> SingleSegmentHeader | MultiSegmentHeader:
    """Read one WFDB header into an immutable, structured description.

    A single-segment header has ``signals``; a multi-segment header has
    ``segments``. This function reads only the requested header file. It does
    not load signal samples or follow multi-segment references. Read a
    referenced segment header separately to obtain its signal metadata. For
    a ``.wfdb`` archive, pass the segment name in ``segment``. This
    function does not replace ``rdheader(..., rd_segments=True)``. Values
    include WFDB header defaults, but ``n_frames`` stays ``None`` if the
    header omits the signal length; it is not inferred from a signal file.

    Parameters
    ----------
    path : str or os.PathLike
        Local record path, HTTP URL, or supported cloud or ``physionet://`` URI, without
        the ``.hea`` extension, or a complete ``.hea`` filename. A local
        ``.wfdb`` archive path is also accepted.
    segment : str, optional
        Name of a segment or layout header inside a ``.wfdb`` archive,
        without the ``.hea`` extension. Requires an archive path. If omitted,
        the archive's main header is read.

    Returns
    -------
    SingleSegmentHeader or MultiSegmentHeader
        Immutable record-line fields and signal or segment entries.

    Examples
    --------
    >>> import wfdb
    >>> header = wfdb.read_header("sample-data/100")
    >>> header.n_signals
    2
    >>> header.signals[0].name
    'MLII'

    """
    path = _normalize_header_filename(path)
    if segment is not None:
        if not is_archive_path(path):
            raise ValueError("segment requires a .wfdb archive path")
        with WFDBArchive(path, mode="r") as archive:
            parsed = _header._parse_header_fields(archive.read_header(segment))
    else:
        parsed = _read_header_fields(path, None)
    return _from_parsed_header(parsed)


def read_channel_header(path: str | os.PathLike[str]) -> SingleSegmentHeader | None:
    """Read the source header that defines a record's signal channels.

    For a single-segment record, return its header. For a variable-layout
    multi-segment record, return its zero-length layout header. For a
    fixed-layout record, return the first non-gap segment header. Return
    ``None`` when all segments are gaps. Only the master and channel-defining
    headers are read; signal samples are not loaded. Calibration and file
    layout describe that one source header, not necessarily every segment.

    Parameters
    ----------
    path : str or os.PathLike
        Local record path or ``.hea`` filename, HTTP URL, supported cloud or
        ``physionet://`` URI, or ``.wfdb`` archive path or URI.

    Returns
    -------
    SingleSegmentHeader or None
        The channel-defining source header, or ``None`` if there is none.

    """
    path = _normalize_header_filename(path)
    main = read_header(path)
    if isinstance(main, SingleSegmentHeader):
        return main
    return _multi_segment_headers(path, main).signal_header


def read_multi_segment_headers(
    path: str | os.PathLike[str],
) -> MultiSegmentHeaderBundle:
    """Read a multi-segment header and its channel-defining segment header.

    For variable layout, read the zero-length layout header. For fixed layout,
    read the first non-gap data segment's header. No signal samples or other
    segment headers are loaded. The returned headers describe their respective
    source files; a segment's calibration need not apply to all segments.

    Parameters
    ----------
    path : str or os.PathLike
        Local record path or ``.hea`` filename, HTTP URL, supported cloud or
        ``physionet://`` URI, or ``.wfdb`` archive path or URI, as for
        ``read_header``.

    Returns
    -------
    MultiSegmentHeaderBundle
        The main header, the segment reference used for signal metadata, and
        that segment's header. The latter two are ``None`` if every segment is
        a gap.

    Raises
    ------
    ValueError
        If the path names a single-segment record or a referenced segment
        contains another multi-segment header, or a variable-layout record
        has no layout header.

    """
    path = _normalize_header_filename(path)
    main = read_header(path)
    if not isinstance(main, MultiSegmentHeader):
        raise ValueError(f"{path!s} is not a multi-segment record")
    return _multi_segment_headers(path, main)


def _multi_segment_headers(path, main):
    """Read one channel-defining header for an already parsed master header."""
    if main.layout == "variable" and main.segments[0].name == "~":
        raise ValueError("Variable-layout record has no layout header")

    references = main.segments[:1] if main.layout == "variable" else main.segments
    reference = next((ref for ref in references if ref.name != "~"), None)
    if reference is None:
        return MultiSegmentHeaderBundle(main, None, None)

    if is_archive_path(path):
        signal = read_header(path, segment=reference.name)
    else:
        directory, _ = _split_path(path)
        signal = read_header(_join_path(directory, reference.name))
    if not isinstance(signal, SingleSegmentHeader):
        raise ValueError(f"{reference.name} is not a single-segment header")
    return MultiSegmentHeaderBundle(main, reference, signal)


@warn_deprecated_pn_dir
def rdheader(record_name, pn_dir=None, rd_segments=False):
    """Read a WFDB header file and return a `Record` or `MultiRecord`.

    The record descriptors are the attributes of the returned object.
    Use ``read_header`` for an immutable, structured header description.

    Parameters
    ----------
    record_name : str
        The name of the WFDB record to be read, without any file
        extensions. If the argument contains any path delimiter
        characters, the argument will be interpreted as PATH/BASE_RECORD.
        Both relative and absolute paths are accepted. If `pn_dir` is set,
        the files are read from PhysioNet, and folders in the database may be
        given in `record_name`, in `pn_dir`, or split between them. Otherwise,
        files are searched for locally, or when `record_name` is a
        supported cloud URI, they are read directly from cloud storage
        via `fsspec`. Supported URIs: `s3://`, `gs://`, `az://`,
        `azureml://`, `memory://`, `physionet://`. Other than for `memory://`
        and `physionet://`, install the appropriate `fsspec` backend (e.g.,
        `s3fs`, `gcsfs`, `adlfs`). `physionet://` URIs read from PhysioNet,
        including restricted databases after `physionet login`.
        To read the header from a local .wfdb archive, pass the path of
        the archive including the .wfdb extension.
    pn_dir : str, optional
        Option used to stream data from Physionet. The Physionet
        database directory from which to find the required record files.
        eg. For record '100' in 'http://physionet.org/content/mitdb'
        pn_dir='mitdb'.
    rd_segments : bool, optional
        Used when reading multi-segment headers. If True, segment headers will
        also be read (into the record object's `segments` field).

    Returns
    -------
    record : Record or MultiRecord
        The WFDB Record or MultiRecord object representing the contents
        of the header read.

    Examples
    --------
    >>> import wfdb
    >>> ecg_record = wfdb.rdheader('100', pn_dir='mitdb')

    """
    dir_name, _ = _split_path(record_name)

    # Read the header, and any segment headers, from a .wfdb archive
    if is_archive_path(record_name):
        _check_archive_read_args(record_name, pn_dir)
        with WFDBArchive(record_name, mode="r") as archive:
            parsed = _read_header_fields(record_name, pn_dir, archive)
            record = _record_from_header_fields(parsed)
            if rd_segments:
                _read_segment_headers(record, dir_name, pn_dir, archive)
        return record

    parsed = _read_header_fields(record_name, pn_dir)
    record = _record_from_header_fields(parsed)

    # If specified, read the segment headers of a multi-segment record
    if rd_segments:
        _read_segment_headers(record, dir_name, pn_dir, None)

    return record


def _read_header_fields(record_name, pn_dir, wfdb_archive=None):
    """Read and parse a source header without creating a public record."""
    if wfdb_archive is not None:
        segment_name = None if is_archive_path(record_name) else record_name
        return _header._parse_header_fields(wfdb_archive.read_header(segment_name))
    if is_archive_path(record_name):
        _check_archive_read_args(record_name, pn_dir)
        with WFDBArchive(record_name, mode="r") as archive:
            return _header._parse_header_fields(archive.read_header())

    _check_source_pn_dir(record_name, pn_dir)
    dir_name, base_record_name = _split_path(record_name)
    file_name = f"{base_record_name}.hea"

    # If this is a cloud path, use fsspec to open the file
    if any(dir_name.startswith(proto) for proto in READ_URI_PROTOCOLS):
        with _fsspec_open(_join_path(dir_name, file_name), mode="rb") as f:
            header_content = _decode_header_bytes(f.read())

    # If the PhysioNet database path is provided, construct the download path using the
    # database version
    elif pn_dir is not None:
        base_record_name, pn_dir = _resolve_pn_dir(record_name, pn_dir)
        file_name = f"{base_record_name}.hea"
        header_content = download._stream_header(file_name, pn_dir)

    # If it isn't a cloud path or a PhysioNet path, we treat as a local file
    else:
        dir_name = os.path.abspath(dir_name)
        with _fsspec_open(
            os.path.join(dir_name, file_name),
            "rb",
        ) as f:
            header_content = _decode_header_bytes(f.read())

    return _header._parse_header_fields(header_content)


class _SingleSegmentReadResult(typing.NamedTuple):
    """Keep selected samples and read options together during a read."""

    record: Record
    values: list[np.ndarray]
    channels: tuple[int, ...]
    sampfrom: int
    sampto: int
    physical: bool
    smooth_frames: bool
    ignore_skew: bool
    return_res: int


class _LoadedSignalValues(typing.NamedTuple):
    """Signal values with explicit physical/digital and frame layout modes."""

    values: "np.ndarray | list[np.ndarray]"
    physical: bool
    expanded: bool

    def set_on_record(self, record: Record) -> None:
        """Validate the mode and fill only its matching legacy signal field."""
        if self.expanded:
            if not isinstance(self.values, list) or len(self.values) != record.n_sig:
                raise ValueError("Expanded signals must have one array per channel")
            arrays = self.values
            dimensions = 1
        else:
            if not isinstance(self.values, np.ndarray):
                raise ValueError("Uniform signals must be a two-dimensional array")
            arrays = [self.values]
            dimensions = 2
        kind = "f" if self.physical else "iu"
        if any(
            not isinstance(array, np.ndarray)
            or array.ndim != dimensions
            or array.dtype.kind not in kind
            for array in arrays
        ):
            raise ValueError("Signal values do not match their loaded mode")
        if self.expanded:
            spf = record.samps_per_frame
            if spf is None or len(spf) != record.n_sig:
                raise ValueError("Expanded signals need samples per frame")
            for ch, (array, samples_per_frame) in enumerate(zip(arrays, spf)):
                expected = record.sig_len * (
                    1 if samples_per_frame is None else samples_per_frame
                )
                if len(array) != expected:
                    raise ValueError(
                        f"Expanded signal {ch} has {len(array)} samples; "
                        f"expected {expected}"
                    )
        elif self.values.shape != (record.sig_len, record.n_sig):
            raise ValueError(
                f"Uniform signal shape {self.values.shape} does not match "
                f"({record.sig_len}, {record.n_sig})"
            )

        field = ("e_" if self.expanded else "") + (
            "p_signal" if self.physical else "d_signal"
        )
        for name in ("p_signal", "d_signal", "e_p_signal", "e_d_signal"):
            setattr(record, name, None)
        setattr(record, field, self.values)


class _ReadSource(typing.NamedTuple):
    """Preserve the source header and requested source coordinates."""

    header: _header._ParsedSingleSegmentHeader | _header._ParsedMultiSegmentHeader
    start: int
    stop: int
    channels: tuple[int, ...]
    signal_header: _header._ParsedSingleSegmentHeader | None


def _record_from_single_segment_read(read: _SingleSegmentReadResult) -> Record:
    """Build a selected `Record` from the loaded signal values."""
    record = read.record
    missing_skew_tail = (
        read.ignore_skew
        and read.sampto < record.sig_len
        and record.skew is not None
        and any(record.skew[ch] not in (None, 0) for ch in read.channels)
    )
    record.e_d_signal = read.values
    record._arrange_fields(
        channels=read.channels,
        sampfrom=read.sampfrom,
        smooth_frames=read.smooth_frames,
    )

    expanded = not read.smooth_frames
    if read.physical:
        record.dac(expanded=expanded, return_res=read.return_res, inplace=True)
        values = record.e_p_signal if expanded else record.p_signal
    else:
        values = record.e_d_signal if expanded else record.d_signal
    _LoadedSignalValues(values, read.physical, expanded).set_on_record(record)

    if not read.ignore_skew and record.skew is not None and any(record.skew):
        record._applied_skew = list(record.skew)
    if read.ignore_skew and record.skew is not None and any(record.skew):
        record._read_skew = tuple(record.skew)
        record._incomplete_skew_tail = missing_skew_tail

    return record


class _HeaderCacheEntry(typing.NamedTuple):
    """Keep the parsed source separate from inferred read fields."""

    source: _header._ParsedSingleSegmentHeader | _header._ParsedMultiSegmentHeader
    effective: _header._ParsedSingleSegmentHeader | _header._ParsedMultiSegmentHeader


def _cached_header_fields(record_name, pn_dir, wfdb_archive, header_cache):
    """Read a source header, or reuse its source and effective cached forms."""
    key = (os.fspath(record_name), pn_dir)
    if header_cache is not None and key in header_cache:
        return header_cache[key]

    parsed = _read_header_fields(record_name, pn_dir, wfdb_archive)
    entry = _HeaderCacheEntry(parsed, parsed)
    if header_cache is not None:
        header_cache[key] = entry
    return entry


def _cached_record_header(record_name, pn_dir, wfdb_archive, header_cache):
    """Build an independent record from source header fields."""
    entry = _cached_header_fields(record_name, pn_dir, wfdb_archive, header_cache)
    return _record_from_header_fields(entry.effective)


def _read_record_header(record_name, dir_name, pn_dir, wfdb_archive, header_cache=None):
    """Read the header of a record that is stored with another record.

    An example is a segment of a multi-segment record.

    Parameters
    ----------
    record_name : str
        The name of the record, without a directory.
    dir_name : str
        The directory of the record files. Ignored if `pn_dir` or
        `wfdb_archive` is set.
    pn_dir : str
        The PhysioNet directory of the record files, if they are on
        PhysioNet.
    wfdb_archive : WFDBArchive or None
        The open .wfdb archive containing the record files, if any.
    header_cache : dict or None
        Parsed headers retained by one DataFrame iterator, if any.

    Returns
    -------
    record : Record or MultiRecord
        The record described by the header.

    """
    if wfdb_archive is not None:
        return _cached_record_header(record_name, pn_dir, wfdb_archive, header_cache)
    if pn_dir is not None:
        return _cached_record_header(record_name, pn_dir, None, header_cache)
    return _cached_record_header(
        _join_path(dir_name, record_name), None, None, header_cache
    )


def _read_segment_headers(record, dir_name, pn_dir, wfdb_archive):
    """Read the segment headers of a multi-segment record into `segments`.

    Single-segment records are left unchanged. See `_read_record_header` for the
    parameters.
    """
    if not isinstance(record, MultiRecord):
        return
    record.segments = [
        (None if s == "~" else _read_record_header(s, dir_name, pn_dir, wfdb_archive))
        for s in record.seg_name
    ]
    # Fill in the sig_name attribute
    record.sig_name = record._get_sig_name()
    # Fill in the sig_segments attribute
    record.sig_segments = record._get_sig_segments()


def _parse_header_content(header_content):
    """Create a `Record` or `MultiRecord` object from the content of a header file.

    The segment headers of a multi-segment record are not read.

    Parameters
    ----------
    header_content : str
        The content of the header file.

    Returns
    -------
    record : Record or MultiRecord
        The record described by the header.

    """
    return _record_from_header_fields(_header._parse_header_fields(header_content))


def _record_from_header_fields(parsed):
    """Materialize an independent legacy record from parsed source fields."""
    fields = parsed.record_fields
    common = {
        "record_name": fields.record_name,
        "n_sig": fields.n_sig,
        "fs": fields.fs,
        "counter_freq": fields.counter_freq,
        "base_counter": fields.base_counter,
        "sig_len": fields.sig_len,
        "base_time": fields.base_time,
        "base_date": fields.base_date,
        "comments": list(parsed.comments),
    }
    if isinstance(parsed, _header._ParsedSingleSegmentHeader):
        signals = parsed.signals
        signal_fields = (
            {}
            if signals is None
            else {
                "file_name": [signal.file_name for signal in signals],
                "fmt": [signal.fmt for signal in signals],
                "samps_per_frame": [signal.samps_per_frame for signal in signals],
                "skew": [signal.skew for signal in signals],
                "byte_offset": [signal.byte_offset for signal in signals],
                "adc_gain": [signal.adc_gain for signal in signals],
                "baseline": [signal.baseline for signal in signals],
                "units": [signal.units for signal in signals],
                "adc_res": [signal.adc_res for signal in signals],
                "adc_zero": [signal.adc_zero for signal in signals],
                "init_value": [signal.init_value for signal in signals],
                "checksum": [signal.checksum for signal in signals],
                "block_size": [signal.block_size for signal in signals],
                "sig_name": [signal.sig_name for signal in signals],
            }
        )
        return Record(**common, **signal_fields)

    segment_names = [segment.seg_name for segment in parsed.segments]
    segment_lengths = [segment.seg_len for segment in parsed.segments]
    record = MultiRecord(
        **common,
        seg_name=segment_names,
        seg_len=segment_lengths,
        layout="variable" if segment_lengths[0] == 0 else "fixed",
    )
    # MultiRecord's constructor derives n_seg only from loaded segment objects;
    # a header-only read has none, so retain the count declared in the header.
    record.n_seg = fields.n_seg
    return record


def _check_archive_read_args(record_name, pn_dir):
    """Reject ambiguous legacy source arguments for a .wfdb archive."""
    if pn_dir is not None:
        raise ValueError("pn_dir cannot be used to read a .wfdb archive")


@deprecated_legacy_name("rdrecord", "read_record")
@warn_deprecated_pn_dir
def rdrecord(
    record_name,
    sampfrom=0,
    sampto=None,
    channels=None,
    physical=True,
    pn_dir=None,
    m2s=True,
    smooth_frames=True,
    ignore_skew=False,
    return_res=64,
    force_channels=True,
    channel_names=None,
    warn_empty=False,
):
    """Read a WFDB record and return a `Record` or `MultiRecord` object.

    The signal and record descriptors are the attributes of the object.

    Parameters
    ----------
    record_name : str
        The name of the WFDB record to be read, without any file
        extensions. If the argument contains any path delimiter
        characters, the argument will be interpreted as PATH/BASE_RECORD.
        Both relative and absolute paths are accepted. If `pn_dir` is set,
        the files are read from PhysioNet, and folders in the database may be
        given in `record_name`, in `pn_dir`, or split between them. Otherwise,
        files are searched for locally, or when `record_name` is a
        supported cloud URI, they are read directly from cloud storage
        via `fsspec`. Supported URIs: `s3://`, `gs://`, `az://`,
        `azureml://`, `memory://`, `physionet://`. Other than for `memory://`
        and `physionet://`, install the appropriate `fsspec` backend (e.g.,
        `s3fs`, `gcsfs`, `adlfs`). `physionet://` URIs read from PhysioNet,
        including restricted databases after `physionet login`.
        To read a record from a local .wfdb archive, pass the path of
        the archive including the .wfdb extension.
    sampfrom : int, optional
        The starting sample number to read for all channels.
    sampto : int, 'end', optional
        The sample number at which to stop reading for all channels.
        Reads the entire duration by default.
    channels : list, optional
        List of integer indices specifying the channels to be read.
        Reads all channels by default.
    physical : bool, optional
        Specifies whether to return signals in physical units in the
        `p_signal` field (True), or digital units in the `d_signal`
        field (False).
    pn_dir : str, optional
        Option used to stream data from Physionet. The Physionet
        database directory from which to find the required record files.
        eg. For record '100' in 'http://physionet.org/content/mitdb'
        pn_dir='mitdb'.
    m2s : bool, optional
        For multi-segment records, combine the segments into one continuous
        `Record` (True, the default), or return a `MultiRecord` whose
        `segments` list preserves them (False). A combined `Record` keeps
        each overlapping segment's name and range in `source_segments`.
    smooth_frames : bool, optional
        Whether to return an (MxN) uniform numpy array in `d_signal`
        or `p_signal` (True), or a list of 1d arrays containing every
        sample in `e_d_signal` or `e_p_signal` (False). In uniform mode,
        samples within each frame are averaged when a channel has more
        than one sample per frame. This option also determines the output
        structure when every channel has one sample per frame.
    ignore_skew : bool, optional
        Used when reading records with at least one skewed signal.
        Specifies whether to apply the skew to align the signals in the
        output variable (False), or to ignore the skew field and load in
        all values contained in the dat files unaligned (True).
    return_res : int, optional
        The numpy array dtype of the returned signals. Options are: 64,
        32, 16, and 8, where the value represents the numpy int or float
        dtype. Note that the value cannot be 8 when physical is True
        since there is no float8 format.
    force_channels : bool, optional
        Used when reading multi-segment variable layout records. Whether
        to update the layout specification record, and the converted
        Record object if `m2s` is True, to match the input `channels`
        argument, or to omit channels in which no read segment contains
        the signals.
    channel_names : list, optional
        List of channel names to return. If this parameter is specified,
        it takes precedence over `channels`.
    warn_empty : bool, optional
        Whether to display a warning if the specified channel indices
        or names are not contained in the record, and no signal is
        returned.

    Returns
    -------
    record : Record or MultiRecord
        The WFDB Record or MultiRecord object representing the contents
        of the record read.

    Notes
    -----
    If a signal range or channel selection is specified when calling
    this function, the resulting attributes of the returned object will
    be set to reflect the section of the record that is actually read,
    rather than necessarily the entire record. For example, if
    `channels=[0, 1, 2]` is specified when reading a 12 channel record,
    the 'n_sig' attribute will be 3, not 12.

    In a combined multi-segment record, `source_segments` uses offsets into
    the returned selection, starting at zero. It includes segments that
    overlap the selected time range even if they have no selected channel
    values. Variable-layout segments are aligned by channel name; gaps and
    absent channels contain missing values.
    Setting `force_channels=True` retains requested channels even when none
    of the selected segments contains them.

    When a digital variable-layout window has no samples for a requested
    channel, its format and calibration fields are unknown. Its samples use
    the minimum integer value of the requested `return_res` as a missing-value
    marker. A wider window that contains the channel may instead use that
    channel's format-specific missing-value marker for the same samples.

    The `rdsamp` function exists as a simple alternative to `rdrecord`
    for the common purpose of extracting the physical signals and a few
    important descriptor fields.

    Examples
    --------
    >>> import wfdb
    >>> record = wfdb.rdrecord('100', pn_dir='mitdb', sampfrom=800,
    ...                        sampto=900, channels=[0, 1])

    """
    return _read_record_with_channel_policy(
        record_name=record_name,
        sampfrom=sampfrom,
        sampto=sampto,
        channels=channels,
        physical=physical,
        pn_dir=pn_dir,
        m2s=m2s,
        smooth_frames=smooth_frames,
        ignore_skew=ignore_skew,
        return_res=return_res,
        force_channels=force_channels,
        channel_names=channel_names,
        warn_empty=warn_empty,
        missing_channels="legacy",
    )


def _read_record_with_channel_policy(
    record_name,
    sampfrom,
    sampto,
    channels,
    physical,
    pn_dir,
    m2s,
    smooth_frames,
    ignore_skew,
    return_res,
    force_channels,
    channel_names,
    warn_empty,
    missing_channels,
):
    """Read a record with the requested unknown-channel-name policy."""
    if is_archive_path(record_name):
        _check_archive_read_args(record_name, pn_dir)
        archive = WFDBArchive(record_name, mode="r")
    else:
        archive = contextlib.nullcontext()

    with archive as wfdb_archive:
        return _rdrecord(
            record_name=record_name,
            sampfrom=sampfrom,
            sampto=sampto,
            channels=channels,
            physical=physical,
            pn_dir=pn_dir,
            m2s=m2s,
            smooth_frames=smooth_frames,
            ignore_skew=ignore_skew,
            return_res=return_res,
            force_channels=force_channels,
            channel_names=channel_names,
            warn_empty=warn_empty,
            wfdb_archive=wfdb_archive,
            missing_channels=missing_channels,
        )


def _modern_read_range_message(error, start, stop):
    """Translate legacy frame-range errors to precise modern argument names."""
    message = str(error)
    if message.startswith("sampto must be greater than sampfrom"):
        return (
            "start must be shorter than the record length"
            if stop is None and start > 0
            else "stop must be greater than start"
        )
    if message.startswith("sampfrom must be shorter than the signal length"):
        return "start must be shorter than the record length"
    if message.startswith("sampto must be shorter than the signal length"):
        return "stop must not exceed the record length"
    if message.startswith(("sampfrom ", "sampto ")):
        return message.replace("sampfrom", "start").replace("sampto", "stop")
    return None


def _normalize_modern_channel_selection(channels, channel_names, missing_channels):
    """Validate modern channel selectors and return normalized lists."""
    if channels is not None and channel_names is not None:
        raise ValueError("channels and channel_names cannot be combined")
    if missing_channels not in ("error", "ignore"):
        raise ValueError("missing_channels must be 'error' or 'ignore'")
    if channel_names is not None:
        if (
            not isinstance(channel_names, (Sequence, np.ndarray))
            or isinstance(channel_names, (str, bytes))
            or (isinstance(channel_names, np.ndarray) and channel_names.ndim != 1)
            or any(not isinstance(name, str) for name in channel_names)
        ):
            raise TypeError("channel_names must be a sequence of strings")
        if len(channel_names) == 0:
            raise ValueError("channel_names must not be empty")
        if len(set(channel_names)) != len(channel_names):
            raise ValueError("channel_names must not contain duplicates")
        channel_names = list(channel_names)
    if channels is not None:
        if (
            not isinstance(channels, (Sequence, np.ndarray))
            or isinstance(channels, (str, bytes))
            or (isinstance(channels, np.ndarray) and channels.ndim != 1)
            or any(
                isinstance(channel, bool) or not hasattr(channel, "__index__")
                for channel in channels
            )
        ):
            raise TypeError("channels must be a sequence of integer indices")
        if len(channels) == 0:
            raise ValueError("channels must not be empty")
        if len(set(operator.index(channel) for channel in channels)) != len(channels):
            raise ValueError("channels must not contain duplicates")
        channels = [operator.index(channel) for channel in channels]
    return channels, channel_names


def _check_new_read_options(kind, layout, resolution, start, stop):
    """Validate representation and frame range options for new readers."""
    if kind not in ("physical", "digital"):
        raise ValueError("kind must be 'physical' or 'digital'")
    if layout not in ("uniform", "expanded"):
        raise ValueError("layout must be 'uniform' or 'expanded'")
    if isinstance(resolution, bool) or resolution not in (8, 16, 32, 64):
        raise ValueError("resolution must be 8, 16, 32, or 64")
    if kind == "physical" and resolution == 8:
        raise ValueError("resolution must be 16, 32, or 64 for physical values")
    _check_new_read_range(start, stop)


def _check_new_read_range(start, stop):
    """Validate the sample range used by new record and annotation readers."""
    if not hasattr(start, "__index__"):
        raise TypeError("start must be an integer")
    if start < 0:
        raise ValueError("start must be a non-negative integer")
    if stop is not None:
        if not hasattr(stop, "__index__"):
            raise TypeError("stop must be an integer")
        if stop < 0:
            raise ValueError("stop must be a non-negative integer")
        if stop <= start:
            raise ValueError("stop must be greater than start")


class _RemovedCombineSegments:
    """Show the migration-only argument clearly in help and signatures."""

    def __repr__(self):
        """Identify the removed option in the public signature."""
        return "<removed in 6.0>"


_REMOVED_COMBINE_SEGMENTS = _RemovedCombineSegments()


def read_record(
    path: str | os.PathLike[str],
    *,
    layout,
    combine_segments=_REMOVED_COMBINE_SEGMENTS,
    start=0,
    stop=None,
    channels=None,
    kind="physical",
    signal_alignment="aligned",
    resolution=64,
    force_channels=True,
    channel_names=None,
    missing_channels="error",
) -> RecordData:
    """Read one selected record with its signal values and metadata.

    This reader shares the WFDB header parser and signal decoder with
    ``rdrecord``. A multi-segment source is combined into one returned view.
    The legacy ``rdsamp`` function continues to return an array and fields
    dictionary.

    Parameters
    ----------
    path : str or os.PathLike
        Record stem or ``.hea`` filename, HTTP URL, cloud URI, or ``.wfdb``
        archive path or URI.
    start, stop : int, optional
        First and exclusive final base frame to read.
    channels : sequence of int or 1D ndarray, optional
        Channel indices to read. Cannot be combined with ``channel_names``.
    kind : {"physical", "digital"}, optional
        Return physical floating values or digital integer values.
    layout : {"uniform", "expanded"}
        Required choice between one value per channel per frame and every
        channel sample. Uniform layout averages multi-frequency channels.
    combine_segments : removed
        Accepted only to give migration guidance. Omit it for combined data;
        use ``read_segments`` for uncombined segments.
    signal_alignment : {"aligned", "raw"}, optional
        Whether returned values have channel skew applied (the default) or
        retain the alignment of the stored file.
    resolution : {8, 16, 32, 64}, optional
        Numeric resolution, as for ``rdrecord``. Physical values cannot use 8.
    force_channels : bool, optional
        Retain requested channels in variable-layout multi-segment records.
        When false, a selection with no channels in the requested range
        raises ``ValueError``.
    channel_names : sequence of str or 1D ndarray, optional
        Channel names to read. Cannot be combined with ``channels``.
    missing_channels : {"error", "ignore"}, optional
        Raise for unknown channel names by default. Use ``"ignore"`` to skip
        them, as ``rdrecord`` does.

    Returns
    -------
    RecordData
        One ``UniformSignals`` or ``ExpandedSignals`` value and a metadata
        snapshot of the returned selection.

    """
    from wfdb.io.signal_values import _from_read_model

    if combine_segments is True:
        raise TypeError(
            "read_record no longer accepts combine_segments in 6.0; "
            "remove the argument because read_record always combines segments"
        )
    if combine_segments is not _REMOVED_COMBINE_SEGMENTS:
        raise TypeError(
            "read_record no longer accepts combine_segments in 6.0; use "
            "read_segments(...) for uncombined segments, or "
            "rdrecord(..., m2s=False) for a mutable MultiRecord"
        )
    _check_new_read_options(kind, layout, resolution, start, stop)
    if signal_alignment not in ("aligned", "raw"):
        raise ValueError("signal_alignment must be 'aligned' or 'raw'")
    channels, channel_names = _normalize_modern_channel_selection(
        channels, channel_names, missing_channels
    )
    normalized_path = _normalize_header_filename(path)
    if is_archive_path(normalized_path):
        _check_archive_read_args(normalized_path, None)
        archive_context = WFDBArchive(normalized_path, mode="r")
    else:
        archive_context = contextlib.nullcontext()
    with archive_context as archive:
        parsed = _read_header_fields(normalized_path, None, archive)
        if isinstance(parsed, _header._ParsedSingleSegmentHeader):
            from wfdb.io._read_model import read_single_segment

            dir_name, _ = _split_path(normalized_path)
            if not any(dir_name.startswith(proto) for proto in READ_URI_PROTOCOLS):
                dir_name = os.path.abspath(dir_name)
            try:
                model = read_single_segment(
                    parsed,
                    dir_name=dir_name,
                    wfdb_archive=archive,
                    start=start,
                    stop=stop,
                    channels=channels,
                    channel_names=channel_names,
                    missing_channels=missing_channels,
                    kind=kind,
                    layout=layout,
                    signal_alignment=signal_alignment,
                    resolution=resolution,
                )
            except (TypeError, ValueError) as error:
                if message := _modern_read_range_message(error, start, stop):
                    raise type(error)(message) from error
                raise
            return _from_read_model(model)
        if isinstance(parsed, _header._ParsedMultiSegmentHeader):
            from wfdb.io._multi_read_model import read_multi_segment

            dir_name, _ = _split_path(normalized_path)
            if not any(dir_name.startswith(proto) for proto in READ_URI_PROTOCOLS):
                dir_name = os.path.abspath(dir_name)
            try:
                model = read_multi_segment(
                    parsed,
                    dir_name=dir_name,
                    wfdb_archive=archive,
                    start=start,
                    stop=stop,
                    channels=channels,
                    channel_names=channel_names,
                    missing_channels=missing_channels,
                    kind=kind,
                    layout=layout,
                    resolution=resolution,
                    force_channels=force_channels,
                )
            except (TypeError, ValueError) as error:
                if message := _modern_read_range_message(error, start, stop):
                    raise type(error)(message) from error
                raise
            return _from_read_model(model)


def _digital_missing_mask(record: Record, expanded: bool, segmented=None):
    """Find digital gaps using each loaded segment's own storage format."""
    field = "e_d_signal" if expanded else "d_signal"
    values = getattr(record, field)
    if segmented is None and not expanded and record.fmt:
        formats = set(record.fmt)
        if len(formats) == 1:
            fmt = formats.pop()
            marker = _signal._digi_nan(fmt) if fmt is not None else None
            if marker is None:
                return None
            missing = values == marker
            return missing if np.any(missing) else None
    if expanded:
        mask = None

        def mark(channel, start, stop, missing):
            nonlocal mask
            if not np.any(missing):
                return
            if mask is None:
                mask = [np.zeros(len(array), dtype=bool) for array in values]
            mask[channel][start:stop] = missing

    else:
        mask = None

        def mark(channel, start, stop, missing):
            nonlocal mask
            if not np.any(missing):
                return
            if mask is None:
                mask = np.zeros(values.shape, dtype=bool)
            mask[start:stop, channel] = missing

    if segmented is None:
        segments = [(record, 0, record.sig_len)]
    else:
        segments = []
        start = 0
        for segment, length in zip(segmented.segments, segmented.seg_len):
            stop = start + length
            if length:
                segments.append((segment, start, stop))
            start = stop

    for segment, first, last in segments:
        for channel in range(record.n_sig):
            factor = (
                record.samps_per_frame[channel]
                if expanded and record.samps_per_frame is not None
                else 1
            )
            factor = 1 if factor is None else factor
            start, stop = first * factor, last * factor
            if segment is None:
                mark(channel, start, stop, True)
                continue
            if segmented is None or segmented.layout == "fixed":
                source_channel = channel
            else:
                name = record.sig_name[channel]
                if name not in segment.sig_name:
                    mark(channel, start, stop, True)
                    continue
                source_channel = segment.sig_name.index(name)
            source_values = getattr(segment, field)
            if source_values is None:
                mark(channel, start, stop, True)
                continue
            source = (
                source_values[source_channel]
                if expanded
                else source_values[:, source_channel]
            )
            fmt = segment.fmt[source_channel]
            marker = (
                np.iinfo(source.dtype).min if fmt is None else _signal._digi_nan(fmt)
            )
            if marker is not None:
                mark(channel, start, stop, source == marker)
    return mask


def _rdrecord(
    record_name,
    sampfrom,
    sampto,
    channels,
    physical,
    pn_dir,
    m2s,
    smooth_frames,
    ignore_skew,
    return_res,
    force_channels,
    channel_names,
    warn_empty,
    wfdb_archive,
    header_cache=None,
    missing_channels="legacy",
):
    """Read a WFDB record.

    See `rdrecord` for the parameters.

    If `wfdb_archive` is set, the record is read from that open
    WFDBArchive. `record_name` is then either the path of the archive,
    to read the archive's record, or the name of a segment stored in the
    archive.

    """
    if header_cache is None:
        header_cache = {}

    dir_name, base_record_name = _split_path(record_name)
    # Update the dir_name using abspath unless it is a cloud path
    if not any(dir_name.startswith(proto) for proto in READ_URI_PROTOCOLS):
        dir_name = os.path.abspath(dir_name)

    # Read the header fields
    if pn_dir is not None:
        record_name, pn_dir = _resolve_pn_dir(record_name, pn_dir)

    cached_header = _cached_header_fields(
        record_name, pn_dir, wfdb_archive, header_cache
    )
    source_header = cached_header.source
    record = _record_from_header_fields(cached_header.effective)

    # If the header omits the signal length, infer it from the first dat file
    # before validating a requested window. This also permits ranged reads.
    if record.sig_len is None:
        record.sig_len = _record_sig_len(record, dir_name, pn_dir, wfdb_archive)
        if header_cache is not None:
            effective_header = replace(
                cached_header.effective,
                record_fields=replace(
                    cached_header.effective.record_fields, sig_len=record.sig_len
                ),
            )
            header_cache[(os.fspath(record_name), pn_dir)] = _HeaderCacheEntry(
                source_header, effective_header
            )

    # Set defaults for sampto and channels input variables
    if sampto is None:
        sampto = record.sig_len

    # channel_names takes precedence over channels
    if channel_names is not None:
        # Figure out the channel indices matching the record, if any.
        if isinstance(record, Record):
            reference_record = record
        else:
            if record.layout == "fixed":
                # Find the first non-empty segment to get the signal
                # names
                first_seg_name = [n for n in record.seg_name if n != "~"][0]
                reference_record = _read_record_header(
                    first_seg_name, dir_name, pn_dir, wfdb_archive, header_cache
                )
            else:
                # Use the layout specification header to get the signal
                # names
                reference_record = _read_record_header(
                    record.seg_name[0],
                    dir_name,
                    pn_dir,
                    wfdb_archive,
                    header_cache,
                )

        if missing_channels == "error":
            available = reference_record.sig_name or []
            missing = list(
                dict.fromkeys(name for name in channel_names if name not in available)
            )
            if missing:
                raise ValueError(
                    f"Unknown channel name(s): {missing!r}; "
                    f"available channel names: {available!r}"
                )
        channels = _get_wanted_channels(
            wanted_sig_names=channel_names,
            record_sig_names=reference_record.sig_name,
        )
        if len(set(channels)) != len(channels):
            raise ValueError("channel_names must not contain duplicates")
        if missing_channels == "ignore" and not channels:
            raise ValueError("None of the requested channel names are present")

    elif channels is None:
        channels = list(range(record.n_sig))

    # Ensure that input fields are valid for the record
    record._check_read_inputs(
        sampfrom, sampto, channels, physical, smooth_frames, return_res
    )

    # If the signal doesn't have the specified channels, there will be
    # no signal. Recall that `rdsamp` is not called on segments of multi
    # segment records if the channels are not present, so this won't
    # break anything.
    signal_header = None
    if not len(channels):
        old_record = record
        record = Record()
        for attr in _header.RECORD_SPECS.index:
            if attr == "n_seg":
                continue
            elif attr in ["n_sig", "sig_len"]:
                setattr(record, attr, 0)
            else:
                setattr(record, attr, getattr(old_record, attr))
        if warn_empty:
            print("None of the specified signals were contained in the record")

    # A single segment record
    elif isinstance(record, Record):
        if not physical:
            for channel in channels:
                if record.fmt[channel] == "0":
                    raise ValueError(
                        f"Signal {record.sig_name[channel]!r} (channel {channel}) "
                        "has format 0 and cannot be represented in a digital "
                        'legacy Record; use read_record(..., kind="digital") '
                        "for masked values."
                    )
        markerless_tails = (
            _signal._format8_missing_skew_tails(
                record.file_name,
                record.fmt,
                record.samps_per_frame,
                record.byte_offset,
                record.skew,
                channels,
                sampfrom,
                sampto,
                dir_name,
                pn_dir,
                wfdb_archive,
            )
            if not ignore_skew
            else [0] * len(channels)
        )
        if not physical and any(markerless_tails):
            raise ValueError(
                "Cannot represent the skewed tail of a format 8 signal in a "
                "digital legacy Record: format 8 has no missing-sample marker. "
                "Use read_record for masked digital values, read physical "
                "values, or set ignore_skew=True."
            )
        values = _signal._rd_segment(
            file_name=record.file_name,
            dir_name=dir_name,
            pn_dir=pn_dir,
            fmt=record.fmt,
            n_sig=record.n_sig,
            sig_len=record.sig_len,
            byte_offset=record.byte_offset,
            samps_per_frame=record.samps_per_frame,
            skew=record.skew,
            init_value=record.init_value,
            sampfrom=sampfrom,
            sampto=sampto,
            channels=channels,
            ignore_skew=ignore_skew,
            no_file=False,
            sig_data=None,
            return_res=return_res,
            wfdb_archive=wfdb_archive,
        )
        record = _record_from_single_segment_read(
            _SingleSegmentReadResult(
                record=record,
                values=values,
                channels=tuple(channels),
                sampfrom=sampfrom,
                sampto=sampto,
                physical=physical,
                smooth_frames=smooth_frames,
                ignore_skew=ignore_skew,
                return_res=return_res,
            )
        )
        if physical:
            for channel, frames in enumerate(markerless_tails):
                if frames:
                    if smooth_frames:
                        record.p_signal[-frames:, channel] = np.nan
                    else:
                        factor = record.samps_per_frame[channel] or 1
                        record.e_p_signal[channel][-frames * factor :] = np.nan

    # A multi segment record
    else:
        # Strategy:
        # 1. Read the required segments and store them in
        # Record objects.
        # 2. Update the parameters of the objects to reflect
        # the state of the sections read.
        # 3. Update the parameters of the overall MultiRecord
        # object to reflect the state of the individual segments.
        # 4. If specified, convert the MultiRecord object
        # into a single Record object.

        # Segments field is a list of Record objects
        # Empty segments store None.

        record.segments = [None] * record.n_seg

        # Variable layout, read the layout specification header
        if record.layout == "variable":
            record.segments[0] = _read_record_header(
                record.seg_name[0], dir_name, pn_dir, wfdb_archive, header_cache
            )

        # The segment numbers and samples within each segment to read.
        seg_numbers, seg_ranges = record._required_segments(sampfrom, sampto)
        # The channels within each segment to read
        seg_channels = record._required_channels(
            seg_numbers, channels, dir_name, pn_dir, wfdb_archive, header_cache
        )
        segment_reads = [
            _SegmentReadSelection(number, read_range[0], read_range[1], tuple(wanted))
            for number, read_range, wanted in zip(
                seg_numbers, seg_ranges, seg_channels, strict=True
            )
        ]

        # Read the desired samples in the relevant segments
        for selection in segment_reads:
            seg_num = selection.number
            # Empty segment or segment with no relevant channels
            if record.seg_name[seg_num] == "~" or not selection.channels:
                record.segments[seg_num] = None
            elif wfdb_archive is not None:
                # Read the segment from the same archive
                record.segments[seg_num] = _rdrecord(
                    record_name=record.seg_name[seg_num],
                    sampfrom=selection.start,
                    sampto=selection.stop,
                    channels=list(selection.channels),
                    physical=physical,
                    pn_dir=None,
                    m2s=True,
                    smooth_frames=smooth_frames,
                    ignore_skew=False,
                    return_res=return_res,
                    force_channels=True,
                    channel_names=None,
                    warn_empty=False,
                    wfdb_archive=wfdb_archive,
                    header_cache=header_cache,
                )
            else:
                # On PhysioNet, the segments are in pn_dir, not in dir_name
                segment_name = record.seg_name[seg_num]
                if pn_dir is None:
                    segment_name = _join_path(dir_name, segment_name)
                record.segments[seg_num] = _rdrecord(
                    record_name=segment_name,
                    sampfrom=selection.start,
                    sampto=selection.stop,
                    channels=list(selection.channels),
                    physical=physical,
                    pn_dir=pn_dir,
                    m2s=True,
                    smooth_frames=smooth_frames,
                    ignore_skew=False,
                    return_res=return_res,
                    force_channels=True,
                    channel_names=None,
                    warn_empty=False,
                    wfdb_archive=None,
                    header_cache=header_cache,
                )

        if record.layout == "variable":
            layout_name = record.seg_name[0]
            if wfdb_archive is None and pn_dir is None:
                layout_name = _join_path(dir_name, layout_name)
            signal_header = _cached_header_fields(
                layout_name, pn_dir, wfdb_archive, header_cache
            ).source
        else:
            first_loaded = next(
                (segment for segment in record.segments if segment is not None), None
            )
            if first_loaded is not None:
                signal_header = first_loaded._read_source.header

        # Arrange the fields of the layout specification segment, and
        # the overall object, to reflect user input.
        record._arrange_fields(
            segment_reads=segment_reads,
            channels=channels,
            sampfrom=sampfrom,
            force_channels=force_channels,
        )

        # Convert object into a single segment Record object
        if m2s:
            record = record.multi_to_single(
                physical=physical,
                expanded=(not smooth_frames),
                return_res=return_res,
            )

    # Perform dtype conversion if necessary
    if isinstance(record, Record) and record.n_sig > 0:
        record._convert_dtype(physical, return_res, smooth_frames)

    record._read_source = _ReadSource(
        source_header, sampfrom, sampto, tuple(channels), signal_header
    )

    return record


def _record_sig_len(record, dir_name, pn_dir, wfdb_archive):
    """Get a record's length, inferring it from a signal file if necessary."""
    if record.sig_len is not None:
        return record.sig_len
    if record.n_sig == 0:
        return 0
    if not isinstance(record, Record):
        raise ValueError("Cannot infer the length of a multi-segment record")

    # A dat file can contain several channels, each with a different number
    # of samples per frame.
    first_file = record.file_name[0]
    tsamps_per_frame = sum(
        spf
        for file_name, spf in zip(record.file_name, record.samps_per_frame)
        if file_name == first_file
    )
    return _signal._infer_sig_len(
        file_name=first_file,
        fmt=record.fmt[0],
        tsamps_per_frame=tsamps_per_frame,
        byte_offset=record.byte_offset[0],
        dir_name=dir_name,
        pn_dir=pn_dir,
        wfdb_archive=wfdb_archive,
    )


def iter_dataframes(
    path,
    chunk_size,
    *,
    start=0,
    stop=None,
    channels=None,
    kind="physical",
    signal_alignment="aligned",
    resolution=64,
    force_channels=True,
    channel_names=None,
    missing_channels="error",
):
    """Yield successive WFDB signal windows as pandas DataFrames.

    The header is read when this function is called; signal windows are read
    during iteration, one at a time. Each frame's index uses its absolute
    position in the record, so consecutive chunks have a continuous time
    index. A DataFrame is a uniform table: signals with multiple samples per
    frame are averaged within each frame. Multi-segment records are merged
    into a single DataFrame for each window. Record and segment headers are
    reused within one iterator, including for remote sources.
    Digital columns use pandas nullable integers, with ``pd.NA`` for samples
    missing in their source segment. A format change or absent channel across
    chunks does not change that representation.

    Parameters
    ----------
    path : str or os.PathLike
        Local record stem or ``.hea`` filename, HTTP URL, supported cloud or
        ``physionet://`` URI, or ``.wfdb`` archive path or URI.
    chunk_size : int
        Maximum number of sample frames in each DataFrame.
    start : int, optional
        First sample frame to read (inclusive).
    stop : int, optional
        Last sample frame to read (exclusive). Defaults to the record length.
    channels : sequence of int or 1D ndarray, optional
        Channel indices to read. Cannot be combined with ``channel_names``.
    kind : {"physical", "digital"}, optional
        Return physical floating values or digital integer values.
    signal_alignment : {"aligned", "raw"}, optional
        Whether returned values have channel skew applied (the default) or
        retain the alignment of the stored file.
    resolution : {8, 16, 32, 64}, optional
        Numeric width of loaded signal values. Physical values cannot use 8.
    force_channels : bool, optional
        Retain requested channels in variable-layout multi-segment records.
    channel_names : sequence of str or 1D ndarray, optional
        Channel names to read. Cannot be combined with ``channels``.
    missing_channels : {"error", "ignore"}, optional
        Whether an unknown channel name raises an error or is skipped.

    Returns
    -------
    iterator of pandas.DataFrame
        Signal values for successive windows. Each index is a
        DatetimeIndex if the record has a base date and time, otherwise a
        TimedeltaIndex. Digital columns use nullable integer dtypes.

    """
    if isinstance(chunk_size, bool):
        raise TypeError("chunk_size must be an integer")
    chunk_size = operator.index(chunk_size)
    if chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer")

    _check_new_read_options(kind, "uniform", resolution, start, stop)
    if signal_alignment not in ("aligned", "raw"):
        raise ValueError("signal_alignment must be 'aligned' or 'raw'")
    channels, channel_names = _normalize_modern_channel_selection(
        channels, channel_names, missing_channels
    )
    path = _normalize_header_filename(path)
    physical = kind == "physical"
    pn_dir = None
    source_header = _read_header_fields(path, pn_dir)
    header = _record_from_header_fields(source_header)
    dir_name, _ = _split_path(path)
    if not any(dir_name.startswith(proto) for proto in READ_URI_PROTOCOLS):
        dir_name = os.path.abspath(dir_name)

    if is_archive_path(path) and header.sig_len is None:
        with WFDBArchive(path, mode="r") as archive:
            sig_len = _record_sig_len(header, dir_name, pn_dir, archive)
    else:
        sig_len = _record_sig_len(header, dir_name, pn_dir, None)
    header.sig_len = sig_len
    effective_header = replace(
        source_header,
        record_fields=replace(source_header.record_fields, sig_len=sig_len),
    )
    header_cache = {
        (os.fspath(path), pn_dir): _HeaderCacheEntry(source_header, effective_header)
    }

    start = operator.index(start)
    stop = sig_len if stop is None else operator.index(stop)
    if start < 0 or start >= sig_len:
        raise ValueError("start must be within the signal length")
    if stop <= start or stop > sig_len:
        raise ValueError("stop must be greater than start and no more than sig_len")

    def chunks():
        for first in range(start, stop, chunk_size):
            last = min(first + chunk_size, stop)
            archive = (
                WFDBArchive(path, mode="r")
                if is_archive_path(path)
                else contextlib.nullcontext()
            )
            with archive as wfdb_archive:
                loaded = _rdrecord(
                    record_name=path,
                    sampfrom=first,
                    sampto=last,
                    channels=channels,
                    physical=physical,
                    pn_dir=pn_dir,
                    m2s=physical,
                    smooth_frames=True,
                    ignore_skew=signal_alignment == "raw",
                    return_res=resolution,
                    force_channels=force_channels,
                    channel_names=channel_names,
                    warn_empty=False,
                    wfdb_archive=wfdb_archive,
                    header_cache=header_cache,
                    missing_channels=missing_channels,
                )
                if not physical and isinstance(loaded, MultiRecord):
                    segmented = loaded
                    record = segmented.multi_to_single(
                        physical=False, return_res=resolution, expanded=False
                    )
                    record._convert_dtype(False, resolution, True)
                    mask = _digital_missing_mask(record, False, segmented)
                    del segmented
                else:
                    record = loaded
                    mask = None if physical else _digital_missing_mask(record, False)
                if not physical and mask is None:
                    mask = np.ma.nomask
            index = _sample_time_index(
                header.fs, first, last, header.base_datetime, record_end=stop
            )
            frame = (
                record.to_dataframe()
                if physical
                else _digital_dataframe(record.d_signal, index, record.sig_name, mask)
            )
            del record
            del loaded, mask
            frame.index = index
            yield frame
            # Rebinding happens after the next read; release this chunk first.
            del frame

    return chunks()


@deprecated_legacy_name("rdsamp", "read_record")
@warn_deprecated_pn_dir
def rdsamp(
    record_name,
    sampfrom=0,
    sampto=None,
    channels=None,
    pn_dir=None,
    channel_names=None,
    warn_empty=False,
    return_res=64,
):
    """Read a WFDB record and return the physical signals and key fields.

    The key fields are a few important descriptor fields.

    Parameters
    ----------
    record_name : str
        The name of the WFDB record to be read, without any file
        extensions. If the argument contains any path delimiter
        characters, the argument will be interpreted as PATH/BASE_RECORD.
        Both relative and absolute paths are accepted. If `pn_dir` is set,
        the files are read from PhysioNet, and folders in the database may be
        given in `record_name`, in `pn_dir`, or split between them. Otherwise,
        files are searched for locally, or when `record_name` is a
        supported cloud URI, they are read directly from cloud storage
        via `fsspec`. Supported URIs: `s3://`, `gs://`, `az://`,
        `azureml://`, `memory://`, `physionet://`. Other than for `memory://`
        and `physionet://`, install the appropriate `fsspec` backend (e.g.,
        `s3fs`, `gcsfs`, `adlfs`). `physionet://` URIs read from PhysioNet,
        including restricted databases after `physionet login`.
    sampfrom : int, optional
        The starting sample number to read for all channels.
    sampto : int, 'end', optional
        The sample number at which to stop reading for all channels.
        Reads the entire duration by default.
    channels : list, optional
        List of integer indices specifying the channels to be read.
        Reads all channels by default.
    pn_dir : str, optional
        Option used to stream data from Physionet. The Physionet
        database directory from which to find the required record files.
        eg. For record '100' in 'http://physionet.org/content/mitdb'
        pn_dir='mitdb'.
    channel_names : list, optional
        List of channel names to return. If this parameter is specified,
        it takes precedence over `channels`.
    warn_empty : bool, optional
        Whether to display a warning if the specified channel indices
        or names are not contained in the record, and no signal is
        returned.
    return_res : int, optional
        The numpy array dtype of the returned signals. Options are: 64,
        32, 16, and 8, where the value represents the numpy int or float
        dtype. Note that the value cannot be 8 when physical is True
        since there is no float8 format.

    Returns
    -------
    signals : ndarray
        A 2d numpy array storing the physical signals from the record.
    fields : dict
        A dictionary containing several key attributes of the read
        record:

        - fs: The sampling frequency of the record.
        - units: The units for each channel.
        - sig_name: The signal name for each channel.
        - comments: Any comments written in the header.

    Notes
    -----
    If a signal range or channel selection is specified when calling
    this function, the resulting attributes of the returned object will
    be set to reflect the section of the record that is actually read,
    rather than necessarily the entire record. For example, if
    `channels=[0, 1, 2]` is specified when reading a 12 channel record,
    the 'n_sig' attribute will be 3, not 12.

    The `rdrecord` function is the base function upon which this one is
    built. It returns all attributes present, along with the signals, as
    attributes in a `Record` object. The function, along with the
    returned data type, has more options than `rdsamp` for users who
    wish to more directly manipulate WFDB content.

    Examples
    --------
    >>> import wfdb
    >>> signals, fields = wfdb.rdsamp('100', pn_dir='mitdb', sampfrom=800,
    ...                               sampto=900, channels=[0, 1])

    """
    _check_source_pn_dir(record_name, pn_dir)
    if pn_dir is not None:
        # check to make sure a cloud path isn't being passed under pn_dir
        if any(pn_dir.startswith(proto) for proto in READ_URI_PROTOCOLS):
            raise ValueError(
                "Cloud paths should be passed under record_name, not under pn_dir"
            )
        if "." not in pn_dir:
            dir_list = pn_dir.split("/")
            pn_dir = posixpath.join(
                dir_list[0], download.get_version(dir_list[0]), *dir_list[1:]
            )

    record = rdrecord(
        record_name=record_name,
        sampfrom=sampfrom,
        sampto=sampto,
        channels=channels,
        physical=True,
        pn_dir=pn_dir,
        m2s=True,
        return_res=return_res,
        channel_names=channel_names,
        warn_empty=warn_empty,
    )

    signals = record.p_signal
    fields = {}
    for field in [
        "fs",
        "sig_len",
        "n_sig",
        "base_date",
        "base_time",
        "units",
        "sig_name",
        "comments",
    ]:
        fields[field] = getattr(record, field)

    return signals, fields


@warn_deprecated_pn_dir
def sampfreq(record_name, pn_dir=None):
    """Read a WFDB header file and return the sampling frequency of each signal.

    Parameters
    ----------
    record_name : str
        The name of the WFDB record to be read, without any file
        extensions. If the argument contains any path delimiter
        characters, the argument will be interpreted as PATH/BASE_RECORD.
        Both relative and absolute paths are accepted. If `pn_dir` is set,
        the files are read from PhysioNet, and folders in the database may be
        given in `record_name`, in `pn_dir`, or split between them. Otherwise,
        files are searched for locally, or when `record_name` is a
        supported cloud URI, they are read directly from cloud storage
        via `fsspec`. Supported URIs: `s3://`, `gs://`, `az://`,
        `azureml://`, `memory://`, `physionet://`. Other than for `memory://`
        and `physionet://`, install the appropriate `fsspec` backend (e.g.,
        `s3fs`, `gcsfs`, `adlfs`). `physionet://` URIs read from PhysioNet,
        including restricted databases after `physionet login`.
    pn_dir : str, optional
        Option used to stream data from Physionet. The Physionet
        database directory from which to find the required record files.
        eg. For record '100' in 'http://physionet.org/content/mitdb'
        pn_dir='mitdb'.

    Returns
    -------
    N/A

    Examples
    --------
    >>> import wfdb
    >>> from contextlib import redirect_stdout
    >>> from io import StringIO
    >>> output = StringIO()
    >>> with redirect_stdout(output):
    ...     wfdb.sampfreq('100', pn_dir='mitdb')
    >>> [line.split() for line in output.getvalue().splitlines()]
    [['MLII', '360'], ['V5', '360']]

    """
    if (pn_dir is not None) and ("." not in pn_dir):
        dir_list = pn_dir.split("/")
        pn_dir = posixpath.join(
            dir_list[0], download.get_version(dir_list[0]), *dir_list[1:]
        )

    record = rdheader(record_name, pn_dir=pn_dir)
    samps_per_frame = [record.fs * samp for samp in record.samps_per_frame]
    sig_name = record.sig_name

    for sig, samp in zip(sig_name, samps_per_frame):
        print(f"{sig}\t{samp}")


@warn_deprecated_pn_dir
def signame(record_name, pn_dir=None, sig_nums=[]):
    """Read a WFDB record file and return the signal names.

    Parameters
    ----------
    record_name : str
        The name of the WFDB record to be read, without any file
        extensions. If the argument contains any path delimiter
        characters, the argument will be interpreted as PATH/BASE_RECORD.
        Both relative and absolute paths are accepted. If `pn_dir` is set,
        the files are read from PhysioNet, and folders in the database may be
        given in `record_name`, in `pn_dir`, or split between them. Otherwise,
        files are searched for locally, or when `record_name` is a
        supported cloud URI, they are read directly from cloud storage
        via `fsspec`. Supported URIs: `s3://`, `gs://`, `az://`,
        `azureml://`, `memory://`, `physionet://`. Other than for `memory://`
        and `physionet://`, install the appropriate `fsspec` backend (e.g.,
        `s3fs`, `gcsfs`, `adlfs`). `physionet://` URIs read from PhysioNet,
        including restricted databases after `physionet login`.
    pn_dir : str, optional
        Option used to stream data from Physionet. The Physionet
        database directory from which to find the required record files.
        eg. For record '100' in 'http://physionet.org/content/mitdb'
        pn_dir='mitdb'.
    sig_nums : list, optional
        A list of the signal numbers to be outputted.

    Returns
    -------
    N/A

    Examples
    --------
    >>> import wfdb
    >>> wfdb.signame('100', pn_dir='mitdb')
    MLII
    V5

    >>> wfdb.signame('100', pn_dir='mitdb', sig_nums=[1])
    V5

    """
    if (pn_dir is not None) and ("." not in pn_dir):
        dir_list = pn_dir.split("/")
        pn_dir = posixpath.join(
            dir_list[0], download.get_version(dir_list[0]), *dir_list[1:]
        )

    record = rdheader(record_name, pn_dir=pn_dir)
    if len(sig_nums) > 0:
        for n in sig_nums:
            try:
                print(record.sig_name[n])
            except IndexError:
                raise Exception(f"sig_nums value {n} out of range")
    else:
        print(*record.sig_name, sep="\n")


@warn_deprecated_pn_dir
def wfdbdesc(record_name, pn_dir=None):
    """Reads specifications for the signals described in the header file for a record.

    Parameters
    ----------
    record_name : str
        The name of the WFDB record to be read, without any file
        extensions. If the argument contains any path delimiter
        characters, the argument will be interpreted as PATH/BASE_RECORD.
        Both relative and absolute paths are accepted. If `pn_dir` is set,
        the files are read from PhysioNet, and folders in the database may be
        given in `record_name`, in `pn_dir`, or split between them. Otherwise,
        files are searched for locally, or when `record_name` is a
        supported cloud URI, they are read directly from cloud storage
        via `fsspec`. Supported URIs: `s3://`, `gs://`, `az://`,
        `azureml://`, `memory://`, `physionet://`. Other than for `memory://`
        and `physionet://`, install the appropriate `fsspec` backend (e.g.,
        `s3fs`, `gcsfs`, `adlfs`). `physionet://` URIs read from PhysioNet,
        including restricted databases after `physionet login`.
    pn_dir : str, optional
        Option used to stream data from Physionet. The Physionet
        database directory from which to find the required record files.
        eg. For record '100' in 'http://physionet.org/content/mitdb'
        pn_dir='mitdb'.

    Returns
    -------
    N/A

    Examples
    --------
    >>> import wfdb
    >>> wfdb.wfdbdesc('100', pn_dir='mitdb')
    Record 100
    Notes
    =====
     69 M 1085 1629 x1
     Aldomet, Inderal
    =====
    <BLANKLINE>
    Starting time: not specified
    Length: 0:30:05.555556 (650000 sample intervals)
    Sampling frequency: 360 Hz
    2 signals
    Group 0, Signal 0:
     File: 100.dat
     Description: MLII
     Gain: 200.0 mV
     Initial value: 995
     Storage format: 212 (1 sample per frame)
     I/O: can be unbuffered
     ADC resolution: 11 bits
     ADC zero: 1024
     Baseline: 1024
     Checksum: -22131
    Group 0, Signal 1:
     File: 100.dat
     Description: V5
     Gain: 200.0 mV
     Initial value: 1011
     Storage format: 212 (1 sample per frame)
     I/O: can be unbuffered
     ADC resolution: 11 bits
     ADC zero: 1024
     Baseline: 1024
     Checksum: 20052

    """
    if (pn_dir is not None) and ("." not in pn_dir):
        dir_list = pn_dir.split("/")
        pn_dir = posixpath.join(
            dir_list[0], download.get_version(dir_list[0]), *dir_list[1:]
        )

    record = rdheader(record_name, pn_dir=pn_dir)
    if type(record) is MultiRecord:
        sub_string = "fixed" if record.segments else "variable"
        seg_string = f" (a {sub_string}-layout multi-segment record)"
    else:
        seg_string = ""

    print(f"Record {record_name}{seg_string}")

    if record.comments:
        print("Notes")
        print("=====")
        for comment in record.comments:
            print(f" {comment}")
        print("=====")
    print()

    try:
        start_time = (
            f"[{datetime.datetime.combine(record.base_date, record.base_time)}]"
        )
    except TypeError:
        start_time = "not specified"
    print(f"Starting time: {start_time}")

    record_length = str(datetime.timedelta(seconds=record.sig_len / record.fs))
    print(f"Length: {record_length} ({record.sig_len} sample intervals)")

    print(f"Sampling frequency: {record.fs} Hz")
    print(f"{record.n_sig} signal{'' if record.n_sig == 1 else 's'}")

    if type(record) is not MultiRecord:
        for i in range(record.n_sig):
            print(f"Group 0, Signal {i}:")
            print(f" File: {record.file_name[i]}")
            print(f" Description: {record.sig_name[i]}")
            print(f" Gain: {record.adc_gain[i]} {record.units[i]}")
            print(f" Initial value: {record.init_value[i]}")
            sample_string = "" if record.samps_per_frame[i] == 1 else "s"
            print(
                f" Storage format: {record.fmt[i]} ({record.samps_per_frame[i]} sample{sample_string} per frame)"
            )
            if record.byte_offset[i]:
                byte_string = f"{record.byte_offset[i]}-byte blocks"
            else:
                byte_string = "can be unbuffered"
            print(f" I/O: {byte_string}")
            print(f" ADC resolution: {record.adc_res[i]} bits")
            print(f" ADC zero: {record.adc_zero[i]}")
            print(f" Baseline: {record.baseline[i]}")
            print(f" Checksum: {record.checksum[i]}")


@warn_deprecated_pn_dir
def wfdbtime(record_name, input_times, pn_dir=None):
    """Convert times to sample numbers, elapsed times and absolute times.

    Use the specified record as a reference for determining the length of a sample
    interval and the absolute time represented by sample number 0. This program accepts
    one or more time arguments (in WFDB standard time format) and produces one line on
    the standard output for each such argument. In each output line, the corresponding
    time is written as a sample number (in the form sNNN), as an elapsed time interval
    in hours, minutes, and seconds from the beginning of the record (in the form
    hh:mm:ss.sss), and as an absolute time and date (in the form [hh:mm:ss.sss
    DD/MM/YYYY]). If the base time for the record is undefined, the absolute time cannot
    be calculated, and in this case the elapsed time appears twice instead.

    Parameters
    ----------
    record_name : str
        The name of the WFDB record to be read, without any file
        extensions. If the argument contains any path delimiter
        characters, the argument will be interpreted as PATH/BASE_RECORD.
        Both relative and absolute paths are accepted. If `pn_dir` is set,
        the files are read from PhysioNet, and folders in the database may be
        given in `record_name`, in `pn_dir`, or split between them. Otherwise,
        files are searched for locally, or when `record_name` is a
        supported cloud URI, they are read directly from cloud storage
        via `fsspec`. Supported URIs: `s3://`, `gs://`, `az://`,
        `azureml://`, `memory://`, `physionet://`. Other than for `memory://`
        and `physionet://`, install the appropriate `fsspec` backend (e.g.,
        `s3fs`, `gcsfs`, `adlfs`). `physionet://` URIs read from PhysioNet,
        including restricted databases after `physionet login`.
    input_times : str, list
        The desired times (or samples) to be converted and displayed for the
        chosen record. This can either be a single string, or a list of
        strings depending on how many results the user would like. The string
        must either be an integer (in which case '1' will be interpreted as 1
        second), a datetime format (hh:mm:ss.sss DD/MM/YYYY), or prefixed with
        the letter 's' if the time at a selected sample is desired (i.e. 's10'
        for sample time). For the datetime format, 0's do not have be filled
        for all values (i.e. '5::' will be interpreted as '05:00:00.000',
        ':5:' will be '00:05:00.000', etc.). The string 'e' can be used to
        represent the end of the record.
    pn_dir : str, optional
        Option used to stream data from Physionet. The Physionet
        database directory from which to find the required record files.
        eg. For record '100' in 'http://physionet.org/content/mitdb'
        pn_dir='mitdb'.

    Returns
    -------
    N/A

    Examples
    --------
    >>> import wfdb

    A single time can be given as a string instead of a list.

    >>> wfdb.wfdbtime('100', 's250', pn_dir='mitdb')
            s250            00:00:00.694                    00:00:00.694

    The elapsed time and date fields are the same, since the record has no
    start time or date.

    >>> wfdb.wfdbtime('100', ['s10', ':5:', '2'], pn_dir='mitdb')
             s10            00:00:00.028                    00:00:00.028
         s108000            00:05:00.000                    00:05:00.000
            s720            00:00:02.000                    00:00:02.000

    A date of '01/01/0001' means that the record has a start time but no date.

    >>> wfdb.wfdbtime('3000003_0003', ['s1', '0:0:05', 'e'],
    ...               pn_dir='mimic3wdb/30/3000003')
              s1            00:00:00.008    [19:46:25.765000 01/01/0001]
            s625            00:00:05.000    [19:46:30.757000 01/01/0001]
           s1028            00:00:08.224    [19:46:33.981000 01/01/0001]

    The final argument gives the same date field as the argument, but a
    different elapsed time.

    >>> wfdb.wfdbtime('3000003_0003',
    ...               ['s1', '::5', 'e', '19:46:34.981 01/01/0001'],
    ...               pn_dir='mimic3wdb/30/3000003')
              s1            00:00:00.008    [19:46:25.765000 01/01/0001]
            s625            00:00:05.000    [19:46:30.757000 01/01/0001]
           s1028            00:00:08.224    [19:46:33.981000 01/01/0001]
           s1153            00:00:09.224    [19:46:34.981000 01/01/0001]

    """
    if (pn_dir is not None) and ("." not in pn_dir):
        dir_list = pn_dir.split("/")
        pn_dir = posixpath.join(
            dir_list[0], download.get_version(dir_list[0]), *dir_list[1:]
        )

    record = rdheader(record_name, pn_dir=pn_dir)
    try:
        start_time = datetime.datetime.combine(record.base_date, record.base_time)
    except TypeError:
        try:
            start_time = record.base_time
        except AttributeError:
            start_time = None

    if type(input_times) is str:
        input_times = [input_times]

    for times in input_times:
        if times == "e":
            sample_num = record.sig_len
            hours, minutes, seconds = _split_elapsed_time(sample_num / record.fs)
        else:
            if times.startswith("s"):
                sample_num = int(times[1:])
                new_times = float(sample_num / record.fs)
                times_split = [f"{new_times}"]
            elif "/" in times:
                out_date = datetime.datetime.strptime(times, "%H:%M:%S.%f %d/%m/%Y")
                try:
                    start_time = datetime.datetime.combine(
                        datetime.date.min, start_time
                    )
                except TypeError:
                    start_time = start_time
                try:
                    elapsed_time = out_date - start_time
                except TypeError:
                    raise Exception("No start date or time provided in the record.")
                total_seconds = elapsed_time.total_seconds()
                # Round half up, as WFDB's strtim does
                sample_num = f"s{math.floor(total_seconds * record.fs + 0.5)}"
                hours, minutes, seconds = _split_elapsed_time(total_seconds)
                out_time = f"{hours:02}:{minutes:02}:{seconds:06.3f}"
                out_date = f"[{out_date.strftime('%H:%M:%S.%f %d/%m/%Y')}]"
                print(f"{sample_num:>12}{out_time:>24}{out_date:>32}")
                continue
            else:
                new_times = times
                times_split = [t if t != "" else "0" for t in times.split(":")]
            if len(times_split) == 1:
                hours, minutes, seconds = _split_elapsed_time(float(new_times))
            elif len(times_split) == 2:
                seconds = float(times_split[1])
                minutes = int(times_split[0])
                hours = 0
            elif len(times_split) == 3:
                seconds = float(times_split[2])
                minutes = int(times_split[1])
                hours = int(times_split[0])
            if seconds >= 60:
                raise Exception("Seconds not in correct format")
            if minutes >= 60:
                raise Exception("Minutes not in correct format")
        out_time = f"{hours:02}:{minutes:02}:{seconds:06.3f}"
        out_date = _get_date_from_time(start_time, hours, minutes, seconds, out_time)
        if not times.startswith("s") and times != "e":
            total_seconds = sum(
                x * 60**i for i, x in enumerate([seconds, minutes, hours])
            )
            sample_num = math.floor(total_seconds * record.fs + 0.5)
        sample_num = "s" + str(sample_num)
        print(f"{sample_num:>12}{out_time:>24}{out_date:>32}")


def _split_elapsed_time(total_seconds):
    """Split a number of seconds into hours, minutes and seconds.

    Parameters
    ----------
    total_seconds : float
        The elapsed time in seconds.

    Returns
    -------
    hours : int
        The number of whole hours.
    minutes : int
        The number of whole minutes after the hours, from 0 to 59.
    seconds : float
        The remaining seconds, less than 60.

    """
    minutes, seconds = divmod(total_seconds, 60)
    hours, minutes = divmod(int(minutes), 60)
    return hours, minutes, seconds


def _get_date_from_time(start_time, hours, minutes, seconds, out_time):
    """Convert a starting time to a date using the elapsed time.

    Parameters
    ----------
    start_time : datetime object
        The time the record start if available.
    hours : int
        The number of hours elapsed.
    minutes : int
        The number of minutes elapsed.
    seconds : int
        The number of seconds elapsed.
    out_time : str
        The string formatted time elapsed for a desired sample, if available.

    Returns
    -------
    out_date : datetime object
        The time the record ends after the caculcated elapsed time.

    """
    if start_time:
        try:
            start_time = (
                datetime.datetime.combine(datetime.date.min, start_time)
                - datetime.datetime.min
            )
        except TypeError:
            start_time = start_time - datetime.datetime.min
        microseconds = int(1000000 * (seconds % 1))
        elapsed_time = datetime.timedelta(
            hours=hours,
            minutes=minutes,
            seconds=int(seconds),
            microseconds=microseconds,
        )
        out_date = start_time + elapsed_time
        out_date = (
            f"[{(datetime.datetime.min + out_date).strftime('%H:%M:%S.%f %d/%m/%Y')}]"
        )
    else:
        out_date = out_time
    return out_date


def _get_wanted_channels(wanted_sig_names, record_sig_names, pad=False):
    """Return the indices of the record channels that match wanted signals.

    Given some wanted signal names, and the signal names contained in a record, return
    the indices of the record channels that intersect.

    Parameters
    ----------
    wanted_sig_names : list
        List of desired signal name strings
    record_sig_names : list
        List of signal names for a single record
    pad : bool, optional
        Whether the output channels is to always have the same number
        of elements and the wanted channels. If True, pads missing
        signals with None.

    Returns
    -------
    list
        The indices of the wanted record channel names.

    """
    if pad:
        return [
            record_sig_names.index(s) if s in record_sig_names else None
            for s in wanted_sig_names
        ]
    else:
        return [
            record_sig_names.index(s) for s in wanted_sig_names if s in record_sig_names
        ]


# ------------------- /Reading Records -------------------#


def _warn_about_replacing_other_files(record_name, file_names, write_dir):
    """Warn when target signal files belong to another record."""
    record_name = record_name or ""

    def file_exists(file_name):
        path = _join_path(os.fspath(write_dir), file_name)
        if is_cloud_path(write_dir):
            opened = _fsspec_open(path)
            return opened.fs.exists(opened.path)
        return os.path.exists(path)

    existing = [
        file_name
        for file_name in dict.fromkeys(file_names)
        if file_name and file_name != "~" and file_exists(file_name)
    ]
    if not existing:
        return
    try:
        header = rdheader(_join_path(os.fspath(write_dir), record_name))
        own = set(getattr(header, "file_name", None) or [])
    except Exception:
        # No readable header of this record, so no file is its own yet.
        own = set()
    others = [file_name for file_name in existing if file_name not in own]
    if others:
        warnings.warn(
            f"Writing record {record_name!r} replaces existing signal files "
            f"{', '.join(others)}, which are named by `file_name`, not "
            "`record_name`. To write a copy of a record under a new name, "
            "set `file_name` too.",
            stacklevel=_caller_stacklevel(),
        )


def _write_model_header(writer, expanded, write_dir, archive, header_encoding):
    """Write a model header from its current fields without encoder methods."""
    values = vars(writer)
    header_fields = {
        field: values.get(field)
        for field in (*_header.RECORD_SPECS.index, *_header.SIGNAL_SPECS.index)
    }
    header_fields["comments"] = values["comments"]
    if writer.uncalibrated_channels:
        header_fields["adc_gain"] = list(header_fields["adc_gain"])
        for channel in writer.uncalibrated_channels:
            header_fields["adc_gain"][channel] = 0.0

    def validate(field, required_channels="all", signal_snapshot=None):
        if field == "adc_gain" and writer.uncalibrated_channels:
            # Conversion used the effective gain of 200. The outgoing header
            # keeps zero to distinguish an uncalibrated source signal.
            effective = list(header_fields[field])
            for channel in writer.uncalibrated_channels:
                effective[channel] = 200.0
            _check_field_value(
                field,
                effective,
                required_channels,
                lookup=header_fields.__getitem__,
            )
            return
        _check_field_value(
            field,
            header_fields[field],
            required_channels,
            signal_snapshot=signal_snapshot,
            lookup=header_fields.__getitem__,
        )

    return _header._write_checked_single_header(
        header_fields, expanded, validate, write_dir, archive, header_encoding
    )


def _write_model_dats(writer, snapshot, expanded, write_dir, archive):
    """Validate and write model digital arrays without SignalMixin methods."""
    field = "e_d_signal" if expanded else "d_signal"
    values = vars(writer)
    digital = values[field]
    _check_field_value(field, digital, lookup=values.__getitem__)
    _signal._check_dat_values(snapshot, digital, expanded, writer.sig_len)
    _signal._write_dat_files(snapshot, digital, expanded, write_dir, archive)


def _write_prepared_files(
    writer, expanded, write_dir, wfdb_archive, header_encoding="classic"
):
    """Write checked header and signal files from prepared encoder fields."""
    # A layout header with no signal files has only a header to write.
    has_signal_files = writer.n_sig > 0 and (
        writer.file_name is None or any(name != "~" for name in writer.file_name)
    )
    if has_signal_files and writer.file_name is not None and "~" in writer.file_name:
        raise ValueError(
            "Writing a record with both null signals (file name '~') and "
            "signals with samples is not supported"
        )

    if (
        writer.checksum is not None
        and has_signal_files
        and not (isinstance(writer, _WriteModel) and writer.checksums_from_values)
    ):
        digital = writer.e_d_signal if expanded else writer.d_signal
        writer.checksum = _signal._resolved_write_checksums(
            digital, writer.checksum, expanded=expanded
        )

    if wfdb_archive is None and has_signal_files and writer.file_name:
        writer._warn_about_replacing_other_files(write_dir)
    with archive_for_writing(wfdb_archive, write_dir) as archive:
        if isinstance(writer, _WriteModel):
            snapshot = _write_model_header(
                writer, expanded, write_dir, archive, header_encoding
            )
        else:
            snapshot = writer._write_checked_header(
                write_dir, expanded, archive, header_encoding
            )
        if has_signal_files:
            if isinstance(writer, _WriteModel):
                _write_model_dats(writer, snapshot, expanded, write_dir, archive)
            else:
                writer._wr_dats(
                    expanded=expanded,
                    write_dir=write_dir,
                    wfdb_archive=archive,
                    signal_snapshot=snapshot,
                )


def _check_annotations_to_write(annotations):
    """Check the `annotations` argument of the record writers.

    Returns a list of (annotator, Annotation) pairs.
    """
    from wfdb.io.annotation import _NON_ANNOTATION_EXTENSIONS, Annotation

    if annotations is None:
        return []
    if not isinstance(annotations, Mapping):
        raise TypeError(
            "annotations must be a mapping of annotator names to Annotation "
            "objects, such as {'atr': annotation}"
        )
    checked = []
    seen = {}
    for annotator, annotation in annotations.items():
        if not isinstance(annotator, str) or not re.fullmatch(
            r"[A-Za-z0-9][A-Za-z0-9_-]*", annotator
        ):
            raise ValueError(
                f"Invalid annotator name {annotator!r}: use letters, digits, "
                "hyphens and underscores, such as 'atr'"
            )
        if "." + annotator.lower() in _NON_ANNOTATION_EXTENSIONS:
            raise ValueError(
                f"{annotator!r} is the extension of a record file, not an annotator"
            )
        if annotator.lower() in seen:
            raise ValueError(
                f"The annotator names {seen[annotator.lower()]!r} and {annotator!r} "
                "differ only in case"
            )
        seen[annotator.lower()] = annotator
        if not isinstance(annotation, Annotation):
            raise TypeError(
                f"annotations[{annotator!r}] must be an Annotation, "
                f"not {type(annotation).__name__}"
            )
        checked.append((annotator, annotation))
    return checked


def _model_frame_count(model):
    """Return the number of frames in the values a write model holds."""
    if model.layout == "uniform":
        return len(model.values)
    if not len(model.values):
        return 0
    return len(model.values[0]) // model.samps_per_frame[0]


def _check_annotation_positions(checked, n_frames):
    """Check that annotations lie within the record they are written with.

    Annotations read from a selection that does not start at frame 0 have
    sample numbers relative to the start of the source record, but the
    selection is written as a record that starts at frame 0. If every
    annotation lies outside the record, this is almost certainly such an
    offset, so it is an error. If only some do, a warning is given.
    """
    hint = (
        "if the annotations were read with start=..., read them with "
        "relative_samples=True so that their sample numbers match the "
        "selection"
    )
    for annotator, annotation in checked:
        samples = np.asarray(annotation.sample)
        if not samples.size:
            continue
        outside = int(np.count_nonzero((samples < 0) | (samples >= n_frames)))
        if outside == samples.size:
            raise ValueError(
                f"Every annotation in annotations[{annotator!r}] is outside the "
                f"record, which has {n_frames} frames; {hint}"
            )
        if outside:
            warnings.warn(
                f"{outside} of the {samples.size} annotations in "
                f"annotations[{annotator!r}] are outside the record, which has "
                f"{n_frames} frames; {hint}",
                UserWarning,
                stacklevel=_caller_stacklevel(),
            )


def _write_model_and_annotations(
    model, name, write_dir, stem, archive_path, annotations, **options
):
    """Write a prepared record and its annotation files.

    Parameters
    ----------
    model : _WriteModel
        The prepared record.
    name : str
        The record name.
    write_dir : str
        The directory or cloud URI of the record's files.
    stem : str
        The path of the record without an extension, which annotation files
        are named after.
    archive_path : str or None
        The full path of the .wfdb archive to write, or None to write separate
        files.
    annotations : mapping of str to Annotation, or None
        The annotation files to write, by annotator name.
    **options
        Passed to `_WriteModel.write`.

    """
    from wfdb.io.annotation import write_annotations

    checked = _check_annotations_to_write(annotations)
    if checked:
        _check_annotation_positions(checked, _model_frame_count(model))
    if archive_path is None and not checked:
        model.write(name, write_dir, None, **options)
        return

    with tempfile.TemporaryDirectory(prefix="wfdb-annotations-") as staging:
        # Encode the annotations first, so that an annotation that cannot be
        # written is reported before any of the record's files are written
        files = []
        for annotator, annotation in checked:
            file = os.path.join(staging, f"{name}.{annotator}")
            write_annotations(file, annotation)
            files.append(file)

        if archive_path is not None:
            # The archive is opened here at its full path, so that it is not
            # placed relative to write_dir a second time. It is saved only if
            # everything is written.
            with WFDBArchive(archive_path, mode="w") as archive:
                model.write(name, write_dir, archive, **options)
                for file in files:
                    archive.add_file(file)
            return

        model.write(name, write_dir, None, **options)
        for annotator, annotation in checked:
            write_annotations(f"{stem}.{annotator}", annotation)


_MAX_FLAC_CHANNELS = 8


def _destination_file_names(
    file_names,
    name: str,
    n_signals: int,
    formats: Sequence[str | None] | None = None,
    samps_per_frame: Sequence[int | None] | None = None,
) -> list[str]:
    """Keep signal file groups while assigning names at the destination.

    Contiguous homogeneous FLAC groups are split so each output file has at
    most eight channels and one samples-per-frame value.
    """
    raw_files = [f"{name}.dat"] * n_signals if file_names is None else list(file_names)
    if not raw_files:
        return []

    can_split_flac = (
        formats is not None
        and len(formats) == len(raw_files)
        and (samps_per_frame is None or len(samps_per_frame) == len(raw_files))
        and util.is_monotonic(raw_files)
    )
    if not can_split_flac:
        groups = list(dict.fromkeys(file for file in raw_files if file != "~"))
        if len(groups) == 1:
            renamed = {groups[0]: f"{name}.dat"}
        else:
            renamed = {file: f"{name}_{index}.dat" for index, file in enumerate(groups)}
        return ["~" if file == "~" else renamed[file] for file in raw_files]

    group_ids: list[int | None] = [None] * len(raw_files)
    next_group = 0
    index = 0
    while index < len(raw_files):
        raw_file = raw_files[index]
        end = index + 1
        while end < len(raw_files) and raw_files[end] == raw_file:
            end += 1

        if raw_file == "~":
            index = end
            continue

        group_formats = {formats[channel] for channel in range(index, end)}
        if (
            len(group_formats) == 1
            and next(iter(group_formats)) in _signal.COMPRESSED_FMTS
        ):
            run_count = 0
            prev_spf = None
            for channel in range(index, end):
                spf = (
                    1
                    if samps_per_frame is None or samps_per_frame[channel] is None
                    else samps_per_frame[channel]
                )
                if run_count == 0 or run_count >= _MAX_FLAC_CHANNELS or spf != prev_spf:
                    current_group = next_group
                    next_group += 1
                    run_count = 0
                group_ids[channel] = current_group
                run_count += 1
                prev_spf = spf
        else:
            current_group = next_group
            next_group += 1
            for channel in range(index, end):
                group_ids[channel] = current_group

        index = end

    if next_group == 1:
        return ["~" if group_id is None else f"{name}.dat" for group_id in group_ids]
    return [
        "~" if group_id is None else f"{name}_{group_id}.dat" for group_id in group_ids
    ]


def _select_signal_field_lists(record: Record, channels) -> None:
    """Select aligned channel fields and project them back to legacy lists."""
    snapshot = _header._capture_signal_fields(
        record, _header.SIGNAL_SPECS.index, record.n_sig
    )
    selected = tuple(snapshot.channels[channel] for channel in channels)
    for field in _header.SIGNAL_SPECS.index:
        setattr(
            record,
            field,
            [getattr(channel, field) for channel in selected]
            if field in snapshot.present_fields
            else None,
        )


def _skew_for_write(record: Record):
    """Omit applied skew and reject a changed skew on an unaligned read."""
    current = record.skew
    applied = getattr(record, "_applied_skew", None)
    read_skew = getattr(record, "_read_skew", None)
    if applied is None:
        if read_skew is not None and current is not None and any(current):
            if len(current) != len(read_skew):
                source_values = iter(read_skew)
                if not all(
                    any(value == source for source in source_values)
                    for value in current
                ):
                    raise ValueError(
                        "Cannot match nonzero skew to source channels after a "
                        "channel-count change; select channels with "
                        "read_record(..., channels=[...]) or clear skew before "
                        "writing."
                    )
            elif tuple(current) != read_skew:
                raise ValueError(
                    "Cannot write a skew that differs from the source read; "
                    "the loaded values do not contain samples for the new skew."
                )
            if getattr(record, "_incomplete_skew_tail", False):
                raise ValueError(
                    "Cannot write raw signal values with nonzero skew: the "
                    "loaded values lack extra tail samples needed "
                    "to preserve alignment. Read the full record or clear skew."
                )
        return current
    if current is None:
        return current
    if len(current) != len(applied):
        if all(value in (None, 0) for value in current):
            return None
        raise ValueError(
            "Cannot match nonzero skew to applied source channels after a "
            "channel-count change; select channels with "
            "read_record(..., channels=[...]) or clear skew before writing."
        )
    changed = [
        index
        for index, (value, source_value) in enumerate(zip(current, applied))
        if value not in (None, 0) and value != source_value
    ]
    if changed:
        raise ValueError(
            "Cannot write new skew for already aligned channel(s) "
            + ", ".join(map(str, changed))
            + "; clear skew to write aligned values, or reread with "
            "raw signal alignment to preserve source skew."
        )
    return None


def _snapshot_record_write_channels(
    record: Record,
    field: str,
    layout: str,
    *,
    ignored_fields: tuple[str, ...] = ("byte_offset", "init_value", "checksum"),
) -> _header._SignalFieldSnapshot:
    """Capture aligned channel fields from the current mutable Record."""
    values = getattr(record, field)
    if layout == "uniform":
        if not isinstance(values, np.ndarray) or values.ndim != 2:
            raise ValueError(f"{field} must be a two-dimensional array")
        n_channels = values.shape[1]
    else:
        if not isinstance(values, (list, tuple)):
            raise ValueError(f"{field} must be a sequence of channel arrays")
        n_channels = len(values)

    mismatches = []
    if record.n_sig is not None:
        if isinstance(record.n_sig, (bool, np.bool_)):
            raise TypeError("n_sig must be an integer")
        try:
            declared = operator.index(record.n_sig)
        except TypeError as error:
            raise TypeError("n_sig must be an integer") from error
        if declared < 0:
            raise ValueError("n_sig must be a non-negative integer")
        if declared != n_channels:
            mismatches.append(f"n_sig={declared}")

    present_fields = set()
    for name in _header.SIGNAL_SPECS.index:
        # Each writer supplies fields it will regenerate or clear.
        if name in ignored_fields:
            continue
        item = getattr(record, name)
        if item is None:
            continue
        if name == "skew" and getattr(record, "_applied_skew", None) is not None:
            try:
                if list(item) == record._applied_skew:
                    continue
            except TypeError:
                pass
        if isinstance(item, (str, bytes)):
            mismatches.append(f"{name} is not a per-channel sequence")
            continue
        try:
            count = len(item)
        except TypeError:
            mismatches.append(f"{name} is not a per-channel sequence")
            continue
        if count != n_channels:
            mismatches.append(f"{name} length {count}")
        else:
            present_fields.add(name)

    if mismatches:
        raise ValueError(
            f"{field} channel count {n_channels} disagrees with: "
            + ", ".join(mismatches)
            + ". For a channel subset, use read_record(..., channels=[...]) "
            "or update n_sig and per-channel fields together."
        )

    return _header._capture_signal_fields(record, present_fields, n_channels)


def _validate_record_write_frames(
    record: Record, field: str, layout: str, snapshot: _header._SignalFieldSnapshot
) -> None:
    """Check a declared frame count before the writer recalculates it."""
    samples_per_frame = None
    if layout == "expanded" and "samps_per_frame" in snapshot.present_fields:
        samples_per_frame = [
            1
            if channel.samps_per_frame is None
            else _positive_samples_per_frame(channel.samps_per_frame, index)
            for index, channel in enumerate(snapshot.channels)
        ]
    if record.sig_len is None:
        return
    if isinstance(record.sig_len, (bool, np.bool_)):
        raise TypeError("sig_len (n_frames) must be an integer")
    try:
        declared = operator.index(record.sig_len)
    except TypeError as error:
        raise TypeError("sig_len (n_frames) must be an integer") from error
    if declared < 0:
        raise ValueError("sig_len (n_frames) must be a non-negative integer")

    values = getattr(record, field)
    if layout == "uniform":
        observed = values.shape[0]
        if observed != declared:
            raise ValueError(
                f"sig_len (n_frames) is {declared}, but {field} has {observed} frames"
            )
        return

    if samples_per_frame is None:
        return  # Existing expanded-signal validation reports the missing field.
    for channel, (array, factor) in enumerate(zip(values, samples_per_frame)):
        expected = declared * factor
        if len(array) != expected:
            raise ValueError(
                f"sig_len (n_frames) is {declared}, but {field}[{channel}] has "
                f"{len(array)} samples; expected {expected} for "
                f"samps_per_frame={factor}"
            )


def _prepare_record_for_write(
    record: Record, name: str, snapshot: _header._SignalFieldSnapshot
) -> Record:
    """Project a validated channel snapshot onto a private writable Record."""
    writable = copy.copy(record)
    for field, value in vars(record).items():
        if isinstance(value, list):
            setattr(writable, field, value.copy())
    writable.record_name = name
    writable.n_sig = snapshot.n_channels
    for field in _header.SIGNAL_SPECS.index:
        if field in ("init_value", "checksum"):
            # The two public writers regenerate these when needed, or retain
            # their already calculated values for a RecordData view.
            continue
        setattr(
            writable,
            field,
            [getattr(channel, field) for channel in snapshot.channels]
            if field in snapshot.present_fields
            else None,
        )
    if "samps_per_frame" in snapshot.present_fields:
        writable.samps_per_frame = [
            1 if channel.samps_per_frame is None else channel.samps_per_frame
            for channel in snapshot.channels
        ]
    writable.file_name = _destination_file_names(
        writable.file_name, name, snapshot.n_channels
    )
    writable.byte_offset = None
    return writable


def _write_adc_gain_baseline(fmt, pmin, pmax):
    """Calculate one channel's calibration from its format and value range."""
    dmin, dmax = _signal._digi_bounds(fmt)
    dmin += 1  # The lowest value represents missing samples.

    if np.isnan(pmin):
        gain, baseline = 1, 1
    elif pmin == pmax:
        if pmin == 0:
            gain, baseline = 1, 1
        else:
            gain, baseline = abs(1 / pmin), 0
    else:
        gain = (dmax - dmin) / (pmax - pmin)
        baseline = dmin - gain * pmin
        baseline = int(np.ceil(baseline) if pmin > 0 else np.floor(baseline))
        if dmin != baseline:
            gain = (dmin - baseline) / pmin
        elif pmin != 0:
            # pmin is less than one digital step from 0, so rounding could
            # put a sample outside [dmin, dmax]. Map pmax to dmax.
            if pmin < 0:
                baseline = dmin + 1
            gain = (dmax - baseline) / pmax

    if baseline > _signal.MAX_I32:
        gain = (_signal.MAX_I32 - dmin) / abs(pmin)
        baseline = _signal.MAX_I32
    elif baseline < _signal.MIN_I32:
        gain = (dmax - _signal.MIN_I32) / pmax
        baseline = _signal.MIN_I32
    return gain, baseline


def _write_adc_params(values, formats, expanded):
    """Calculate calibration from the selected physical arrays and formats."""
    if expanded:
        minvals = [float(np.fmin.reduce(channel)) for channel in values]
        maxvals = [float(np.fmax.reduce(channel)) for channel in values]
        if any(math.isinf(value) for value in minvals + maxvals):
            raise ValueError("Signal contains inf. Cannot perform adc.")
    else:
        if np.where(np.isinf(values))[0].size:
            raise ValueError("Signal contains inf. Cannot perform adc.")
        minvals = np.fmin.reduce(values, axis=0).astype("float64")
        maxvals = np.fmax.reduce(values, axis=0).astype("float64")

    calibrated = [
        _write_adc_gain_baseline(fmt, pmin, pmax)
        for fmt, pmin, pmax in zip(formats, minvals, maxvals, strict=True)
    ]
    return [gain for gain, _ in calibrated], [baseline for _, baseline in calibrated]


class _FlattenedWriteFields(typing.NamedTuple):
    """Values and metadata selected for one flattened record write."""

    units: list[str]
    formats: Sequence[str | None] | None
    gains: Sequence[float | None] | None
    baselines: Sequence[int | None] | None
    digital: "np.ndarray | Sequence[np.ndarray] | None"
    needs_calibration: bool


def _flattened_write_fields(
    *,
    n_sig,
    units,
    formats,
    file_names,
    gains,
    baselines,
    digital,
    physical,
    expanded,
    formats_explicit=False,
):
    """Choose flattened write fields from explicit metadata and signal arrays."""
    if units is None:
        raise ValueError(
            "Flattened record has inconsistent units; set units before writing"
        )
    units = [unit if unit is not None else "NU" for unit in units]

    formats_complete = formats is not None and all(fmt is not None for fmt in formats)
    formats_share_files = False
    if formats_complete and file_names is not None:
        formats_by_file = {}
        for name, fmt in zip(file_names, formats):
            if name in formats_by_file and formats_by_file[name] != fmt:
                formats_share_files = True
                break
            formats_by_file[name] = fmt
    complete_gain = gains is not None and all(gain is not None for gain in gains)
    complete_baseline = baselines is not None and all(
        value is not None for value in baselines
    )

    if digital is None:
        if physical is None:
            raise ValueError("No signal values are available for this layout")
        if not (
            formats_complete
            and not formats_share_files
            and complete_gain
            and complete_baseline
        ):
            return _FlattenedWriteFields(
                units,
                formats if formats_explicit else ["32"] * n_sig,
                gains,
                baselines,
                None,
                True,
            )
        return _FlattenedWriteFields(units, formats, gains, baselines, None, False)

    if not formats_complete or formats_share_files:
        old_formats = formats or [None] * n_sig
        new_nan = _signal._digi_nan("32")
        signals = digital if expanded else digital.T
        recoded = []
        for signal, fmt in zip(signals, old_formats):
            old_nan = (
                _signal._digi_nan(fmt)
                if fmt is not None
                else np.iinfo(signal.dtype).min
            )
            signal = signal.astype("int64", copy=True)
            if old_nan is not None:
                signal[signal == old_nan] = new_nan
            recoded.append(signal)
        digital = recoded if expanded else np.column_stack(recoded)
        formats = ["32"] * n_sig

    gains = [gain if gain is not None else 1.0 for gain in (gains or [None] * n_sig)]
    baselines = [
        value if value is not None else 0 for value in (baselines or [None] * n_sig)
    ]
    return _FlattenedWriteFields(units, formats, gains, baselines, digital, False)


def _apply_flattened_write_fields(writer, expanded, *, formats_explicit=False):
    """Apply explicit flattened fields to either writable representation."""
    fields = _flattened_write_fields(
        n_sig=writer.n_sig,
        units=writer.units,
        formats=writer.fmt,
        file_names=writer.file_name,
        gains=writer.adc_gain,
        baselines=writer.baseline,
        digital=writer.e_d_signal if expanded else writer.d_signal,
        physical=writer.e_p_signal if expanded else writer.p_signal,
        expanded=expanded,
        formats_explicit=formats_explicit,
    )
    writer.units = fields.units
    writer.fmt = fields.formats
    if fields.needs_calibration:
        writer.adc_gain, writer.baseline = writer.calc_adc_params()
        return
    writer.adc_gain = fields.gains
    writer.baseline = fields.baselines
    if fields.digital is not None:
        if expanded:
            writer.e_d_signal = fields.digital
        else:
            writer.d_signal = fields.digital


@dataclass(eq=False)
class _WriteModel:
    """Capture one selected value form and current fields for a private write.

    Arrays stay shared until conversion needs a new digital array.
    """

    values: "np.ndarray | tuple[np.ndarray, ...]"
    field: str
    layout: str
    channels: _header._SignalFieldSnapshot
    record_fields: tuple[tuple[str, object], ...]
    encoder_signal_fields: tuple[tuple[str, object], ...]
    skew: tuple[int | None, ...] | None
    from_segments: bool
    checksums_from_values: bool = False
    uncalibrated_channels: tuple[int, ...] = ()

    def _warn_about_replacing_other_files(self, write_dir):
        """Warn from this model's current destination fields."""
        _warn_about_replacing_other_files(self.record_name, self.file_name, write_dir)

    def check_field(
        self,
        field,
        required_channels="all",
        *,
        signal_snapshot=None,
        header_fields: Mapping[str, object] | None = None,
    ):
        """Validate one field from the model's current explicit values."""
        values = header_fields if header_fields is not None else vars(self)
        _check_field_value(
            field,
            values[field],
            required_channels,
            signal_snapshot=signal_snapshot,
            lookup=values.__getitem__,
        )

    def __post_init__(self) -> None:
        """Initialize the encoder fields from the model's channel snapshot."""
        resolved_skew = self.skew
        fields = dict(self.record_fields + self.encoder_signal_fields)
        self.record_name = None
        self.n_sig = self.channels.n_channels
        for field in (
            "fs",
            "counter_freq",
            "base_counter",
            "sig_len",
            "base_time",
            "base_date",
            "comments",
        ):
            value = fields.get(field)
            setattr(
                self,
                field,
                list(value) if field == "comments" and value is not None else value,
            )
        for field in _header.SIGNAL_SPECS.index:
            if field in ("init_value", "checksum"):
                value = fields.get(field)
                setattr(self, field, list(value) if value is not None else None)
            else:
                setattr(
                    self,
                    field,
                    [getattr(channel, field) for channel in self.channels.channels]
                    if field in self.channels.present_fields
                    else None,
                )
        if "samps_per_frame" in self.channels.present_fields:
            self.samps_per_frame = [
                1 if channel.samps_per_frame is None else channel.samps_per_frame
                for channel in self.channels.channels
            ]
        self.byte_offset = None
        self.skew = None if resolved_skew is None else list(resolved_skew)
        self.p_signal = self.d_signal = None
        self.e_p_signal = self.e_d_signal = None
        setattr(
            self,
            self.field,
            list(self.values) if self.layout == "expanded" else self.values,
        )

    @classmethod
    def from_record(
        cls,
        record: Record,
        field: str,
        layout: str,
        alignment: str | None,
    ) -> "_WriteModel":
        """Convert current Record fields at the write boundary."""
        _require_signal_alignment(record, alignment)
        if alignment is not None:
            record = copy.copy(record)
            record._declare_signal_alignment(alignment, field)
        channels = _snapshot_record_write_channels(record, field, layout)
        _validate_record_write_frames(record, field, layout, channels)
        selected_values = getattr(record, field)
        skew = _skew_for_write(record)
        values = selected_values
        if layout == "expanded":
            values = tuple(values)

        scalar_fields = (
            "fs",
            "counter_freq",
            "base_counter",
            "sig_len",
            "base_time",
            "base_date",
            "comments",
        )
        fields = tuple(
            (name, tuple(value) if isinstance(value, list) else value)
            for name in scalar_fields
            if (value := getattr(record, name)) is not None
        )
        encoder_signal_fields = tuple(
            (name, tuple(value) if isinstance(value, list) else value)
            for name in ("init_value", "checksum")
            if (value := getattr(record, name)) is not None
        )
        return cls(
            values=values,
            field=field,
            layout=layout,
            channels=channels,
            record_fields=fields,
            encoder_signal_fields=encoder_signal_fields,
            skew=None if skew is None else tuple(skew),
            from_segments=record.source_segments is not None,
        )

    def write(
        self,
        name: str,
        write_dir: str = "",
        archive_path=None,
        *,
        derive_features: bool = True,
        refresh_features: bool = False,
        signed_checksums: bool = False,
        formats_explicit: bool = False,
        header_encoding: str = "classic",
    ) -> None:
        """Validate, prepare, and encode this model without a Record adapter."""
        _header._check_header_encoding(header_encoding)
        self.record_name = name
        self.file_name = _destination_file_names(self.file_name, name, self.n_sig)
        expanded = self.layout == "expanded"
        physical = self.field in ("p_signal", "e_p_signal")

        if physical:
            # Flattened reads can retain a baseline when segment gains
            # disagree. Their incomplete calibration is replaced below.
            if not self.from_segments:
                if self.fmt is None and (
                    self.adc_gain is not None or self.baseline is not None
                ):
                    raise ValueError("fmt is required when adc_gain or baseline is set")
                if (self.adc_gain is None) != (self.baseline is None):
                    raise ValueError("adc_gain and baseline must be provided together")
        else:
            missing = [
                field
                for field in ("fmt", "adc_gain", "baseline")
                if getattr(self, field) is None
            ]
            if missing:
                raise ValueError(
                    "Digital values require " + ", ".join(missing) + " to write"
                )

        if not derive_features:
            # RecordData used to check writable formats before ADC conversion.
            self._check_writable_formats()

        physical_checked = False
        if physical and not self.from_segments:
            physical_checked = self._validate_physical_values_if_ready()

        if physical and derive_features and not self.from_segments:
            self._prepare_calibration()

        if self.from_segments:
            if derive_features:
                # The modern Record writer defaults the selected header
                # before adapting flattened segments to their target format.
                self._prepare_defaults()
            _apply_flattened_write_fields(
                self, expanded, formats_explicit=formats_explicit
            )
            digital = self.e_d_signal if expanded else self.d_signal
            if digital is None:
                physical_checked = self._validate_physical_values_if_ready()
                converted = self._adc_values_for_write(expanded)
                if expanded:
                    self.e_d_signal = converted
                else:
                    self.d_signal = converted
            self._prepare_digital_features(expanded=expanded)
        elif derive_features:
            self._prepare_digital_features(expanded=expanded, convert=physical)
        elif physical:
            converted = self._adc_values_for_write(expanded)
            if expanded:
                self.e_d_signal = converted
            else:
                self.d_signal = converted
        if refresh_features and not self.from_segments:
            # Selected read values may have been edited since decoding.
            # Derive sample-dependent header fields from the values written.
            self._prepare_digital_features(expanded=expanded)
        if derive_features or self.from_segments:
            self._prepare_defaults()
        self._validate_values_before_write(physical_checked=physical_checked)
        self.file_name = _destination_file_names(
            self.file_name,
            name,
            self.n_sig,
            formats=self.fmt,
            samps_per_frame=self.samps_per_frame if expanded else None,
        )
        for field in ("init_value", "checksum"):
            values = getattr(self, field)
            if values is not None:
                setattr(
                    self,
                    field,
                    [
                        int(value) if isinstance(value, np.integer) else value
                        for value in values
                    ],
                )
        if signed_checksums and self.checksums_from_values:
            self.checksum = [(value + 32768) % 65536 - 32768 for value in self.checksum]
        self._write_files(write_dir, archive_path, header_encoding)

    def _adc_values_for_write(self, expanded):
        """Convert the selected physical arrays without a Record method."""
        values = self.e_p_signal if expanded else self.p_signal
        return _signal._adc_values(
            values, self.fmt, self.adc_gain, self.baseline, expanded=expanded
        )

    def _prepare_digital_features(
        self, *, expanded: bool, convert: bool = False
    ) -> None:
        """Derive frame counts, initial values, and checksums from digital data."""
        if convert:
            self.check_field("e_p_signal" if expanded else "p_signal")
            for field in ("fmt", "adc_gain", "baseline"):
                self.check_field(field, "all")
            converted = self._adc_values_for_write(expanded)
            if expanded:
                self.e_d_signal = converted
            else:
                self.d_signal = converted

        field = "e_d_signal" if expanded else "d_signal"
        self.check_field(field)
        digital = getattr(self, field)
        self.sig_len, self.n_sig, self.init_value, self.checksum = (
            _signal._digital_feature_values(
                digital, self.samps_per_frame, expanded=expanded
            )
        )
        self.checksums_from_values = True

    def _prepare_defaults(self) -> None:
        """Fill the selected header defaults on the model's current fields."""
        self.check_field("n_sig")
        snapshot = _header._capture_write_signal_fields(
            self, _header.SIGNAL_SPECS.index
        )
        values = {
            field: getattr(self, field)
            for field in _header.RECORD_SPECS.index
            if field != "n_seg"
        }
        values["comments"] = self.comments
        record_fields, signal_fields = _header._single_segment_write_fields(
            values, self.n_sig, snapshot, self.check_field
        )
        for field in record_fields:
            self._apply_default(field)
        for field in signal_fields:
            self._apply_default(field, snapshot)

    def _apply_default(self, field, snapshot=None) -> None:
        """Apply a shared default to the model's current field values."""
        value = _header._single_segment_write_default(
            field, getattr(self, field, None), self.n_sig, self.fmt, snapshot
        )
        if value is _header._AUTO_FILE_NAME:
            value = _header._auto_signal_file_names(
                self.record_name,
                self.n_sig,
                self.fmt,
                self.samps_per_frame,
                snapshot,
            )
        if value is not None:
            setattr(self, field, value)

    def _prepare_calibration(self) -> None:
        """Resolve format and calibration before inherited feature setup."""
        if self.fmt is None:
            self.check_field(self.field)
            values = list(self.values) if self.layout == "expanded" else self.values
            self.fmt = _signal._wfdb_fmt(_signal.est_res(values))
        if self.adc_gain is None:
            self.check_field("fmt", "all")
            self.adc_gain, self.baseline = self.calc_adc_params()

    def calc_adc_params(self):
        """Calculate calibration directly from this model's selected values."""
        return _write_adc_params(self.values, self.fmt, self.layout == "expanded")

    def _validate_physical_values_if_ready(self) -> bool:
        """Check physical samples before ADC when calibration is complete."""
        if any(
            values is None or any(value is None for value in values)
            for values in (self.fmt, self.adc_gain, self.baseline)
        ):
            return False
        if any(fmt not in _signal.WRITABLE_FMTS for fmt in self.fmt):
            return False
        from wfdb.io.signal_values import _validate_physical_values_for_write

        _validate_physical_values_for_write(
            self.values,
            self.fmt,
            self.adc_gain,
            self.baseline,
            self.layout == "expanded",
        )
        return True

    def _validate_values_before_write(self, *, physical_checked: bool) -> None:
        """Reject samples that cannot be encoded before creating output files."""
        from wfdb.io.signal_values import (
            _validate_encoded_digital_values_for_write,
            _validate_physical_values_for_write,
        )

        self._check_writable_formats()
        expanded = self.layout == "expanded"
        if self.field in ("p_signal", "e_p_signal") and not physical_checked:
            _validate_physical_values_for_write(
                self.values, self.fmt, self.adc_gain, self.baseline, expanded
            )
        else:
            digital = self.e_d_signal if expanded else self.d_signal
            if digital is not None:
                _validate_encoded_digital_values_for_write(digital, self.fmt, expanded)

    def _write_files(self, write_dir: str, archive_path, header_encoding: str) -> None:
        """Write the prepared model through the shared low-level encoders."""
        check_cloud_write(write_dir, archive_path)
        if is_cloud_path(write_dir):
            if self.n_sig and self.file_name:
                self._warn_about_replacing_other_files(write_dir)
            with staged_cloud_write(write_dir, self.record_name + ".hea") as staging:
                self._write_files(staging, None, header_encoding)
            return

        self._check_writable_formats()
        _write_prepared_files(
            self,
            self.layout == "expanded",
            write_dir,
            archive_path,
            header_encoding,
        )

    def _check_writable_formats(self) -> None:
        """Reject unsupported formats before physical-to-digital conversion."""
        if self.fmt is not None:
            unsupported = sorted(
                (
                    fmt
                    for fmt in set(self.fmt)
                    if fmt is not None
                    and fmt != "0"
                    and fmt not in _signal.WRITABLE_FMTS
                ),
                key=str,
            )
            if unsupported:
                raise ValueError(
                    "This library currently only supports writing the "
                    "following formats: "
                    + ", ".join(_signal.WRITABLE_FMTS)
                    + " (unsupported: "
                    + ", ".join(map(str, unsupported))
                    + ")"
                )


def _require_signal_alignment(record: Record, alignment: str | None) -> None:
    """Require an explicit declaration before writing values with source skew."""
    if alignment is not None and alignment not in ("aligned", "raw"):
        raise ValueError("signal_alignment must be 'aligned' or 'raw'")
    if alignment is None and record.skew is not None and any(record.skew):
        names = record.sig_name if isinstance(record.sig_name, (list, tuple)) else ()
        channels = []
        for index, skew in enumerate(record.skew):
            if skew in (None, 0):
                continue
            label = f"channel {index}"
            if index < len(names) and isinstance(names[index], str):
                label += f" ({names[index]})"
            channels.append(f"{label} has skew {skew}")
        raise ValueError(
            "; ".join(channels)
            + ". Nonzero skew requires signal_alignment: 'aligned' means skew "
            "was applied when reading, or values were filtered or trimmed "
            "from that aligned read; 'raw' means values still have the "
            "file's skew, as from signal_alignment='raw' on a read."
        )


def write_record(
    path: str | os.PathLike[str],
    record: "Record | RecordData | SegmentedRecordData",
    *,
    kind: str | None = None,
    layout: str | None = None,
    signal_alignment: str | None = None,
    formats: str | tuple[str, ...] | list[str] | None = None,
    adc_gain: list[float] | tuple[float, ...] | None = None,
    baseline: list[int] | tuple[int, ...] | None = None,
    annotations: "Mapping[str, Annotation] | None" = None,
    header_encoding: str = "classic",
) -> None:
    """Write a ``Record``, ``RecordData``, or ``SegmentedRecordData`` to ``path``.

    The destination is a local record stem, a supported cloud URI, or a local
    ``.wfdb`` archive path. A selected or flattened record is written as its
    current in-memory view, rather than reconstructing the source file layout.
    A ``SegmentedRecordData`` from ``read_segments`` is written as a
    multi-segment record using the same writer as ``write_segments``,
    preserving segment boundaries and gaps. The caller's record is not
    changed. Legacy ``MultiRecord`` objects are not supported; read
    multi-segment records with ``read_segments`` instead.

    Parameters
    ----------
    path : str or os.PathLike
        Output record stem without ``.hea`` or ``.dat``, or a local ``.wfdb``
        archive path.
    record : Record, RecordData, or SegmentedRecordData
        The loaded record view to write. A ``RecordData`` uses the same
        behavior as its ``write`` method, and a ``SegmentedRecordData`` uses
        the same writer as ``write_segments``.
    kind : {"physical", "digital"}, optional
        Signal kind to write when needed to select one loaded form of a
        ``Record``. Not accepted for ``RecordData`` or
        ``SegmentedRecordData``.
    layout : {"uniform", "expanded"}, optional
        Signal layout to write when needed to select one loaded form of a
        ``Record``. Not accepted for ``RecordData`` or
        ``SegmentedRecordData``.
    signal_alignment : {"aligned", "raw"}, optional
        Alignment of the selected values. Required when any channel has
        nonzero skew. This does not shift samples or change ``record``.
        Either value has no effect when the record has no skew.
    formats : str or sequence of str, optional
        Target storage format for all channels or one format per channel of
        ``RecordData`` or ``SegmentedRecordData`` (in master order). Not
        accepted for ``Record``; use its ``fmt`` field.
    adc_gain : sequence of float, optional
        Positive finite gain for each physical ``RecordData`` channel. Provide
        together with ``baseline``. Not accepted for ``Record`` or
        ``SegmentedRecordData``.
    baseline : sequence of int, optional
        Signed 32-bit baseline for each physical ``RecordData`` channel.
        Provide together with ``adc_gain``. Not accepted for ``Record`` or
        ``SegmentedRecordData``.
    annotations : mapping of str to Annotation, optional
        Annotation files to write with the record, by annotator name, such as
        ``{"atr": annotation}``. Each is written as a file named after the
        record with the annotator as its extension, such as ``100.atr``: in
        the archive for a ``.wfdb`` path, or next to the header file
        otherwise. Every annotation is checked before any file is written.
        Sample numbers must be relative to the start of the values written
        (including any leading gaps of a segmented record): read the
        annotations of a selection with ``relative_samples=True``.
        An archive is saved only if everything is written; separate files
        are written one at a time, so a failure while writing them, such as
        a full disk, can leave the record without some of its annotations.
    header_encoding : {"classic", "json"}, optional
        The encoding of the header file: the classic text lines (the default)
        or JSON. JSON headers hold the same fields, but cannot be read by
        versions of WFDB software that predate them.

    Returns
    -------
    None

    Notes
    -----
    ``RecordData`` and its ``write`` method produce identical files. For a
    ``Record``, digital values are written directly. Physical values are
    converted to digital samples and may differ after reading because of
    quantization. For ``Record``, missing calibration and header defaults are
    calculated for physical values. For physical ``RecordData``, paired
    ``adc_gain`` and ``baseline`` options override its selected calibration.
    Digital values require a storage format, ``adc_gain``, and ``baseline``.
    Source byte offsets are not copied to the new file. This function does not
    promise byte-for-byte reproduction of source files. If ``n_sig`` is set, it must
    match the selected signal array's channel count. Retained per-channel
    header fields must have that same number of entries. A ``ValueError``
    lists all mismatches before any files are written. ``byte_offset`` is
    cleared, and ``init_value`` and ``checksum`` are regenerated, so their
    input lengths are not checked. If ``n_sig`` is unset, the writer derives
    it from the selected array on a copy of the record. If ``sig_len`` is set,
    it must match the selected values' frame count; otherwise, the writer
    derives it from those values. New nonzero skew on samples already aligned
    during reading is rejected before writing files. Writing a record with
    nonzero skew requires an explicit alignment choice.
    Samples outside the storage format's range raise ``ValueError`` before
    any output file is created.
    Pass ``signal_alignment="raw"`` after replacing aligned values with raw
    values.
    To write raw unaligned values with source skew, read with
    ``signal_alignment="raw"`` first; changing
    that read's skew is rejected because the values may lack the extra samples.
    A manually reduced channel list can retain source skew when its values
    remain in source order; use ``read_record(..., channels=[...])`` when
    selecting channels from a source. A short raw-aligned read cannot
    be written with nonzero skew because it lacks the extra tail samples
    needed to preserve alignment. Read the full source or clear skew first.

    """
    if isinstance(record, RecordData):
        if kind is not None or layout is not None:
            raise ValueError(
                "kind and layout apply only to Record; RecordData already "
                "has one signal kind and layout"
            )
        record.write(
            path,
            signal_alignment=signal_alignment,
            formats=formats,
            adc_gain=adc_gain,
            baseline=baseline,
            annotations=annotations,
            header_encoding=header_encoding,
        )
        return
    from wfdb.io.segment_values import SegmentedRecordData

    if isinstance(record, SegmentedRecordData):
        unsupported = [
            name
            for name, value in (
                ("kind", kind),
                ("layout", layout),
                ("adc_gain", adc_gain),
                ("baseline", baseline),
            )
            if value is not None
        ]
        if unsupported:
            options = ", ".join(unsupported)
            verb = "is" if len(unsupported) == 1 else "are"
            raise ValueError(f"{options} {verb} not supported for SegmentedRecordData")
        record.write(
            path,
            signal_alignment=signal_alignment,
            formats=formats,
            annotations=annotations,
            header_encoding=header_encoding,
        )
        return
    if isinstance(record, MultiRecord):
        raise TypeError(
            "write_record does not write MultiRecord; read multi-segment "
            "records with read_segments and write them with write_record "
            "or write_segments"
        )
    if not isinstance(record, Record):
        raise TypeError("record must be a Record, RecordData, or SegmentedRecordData")
    if adc_gain is not None or baseline is not None:
        raise TypeError(
            "adc_gain and baseline write options apply only to physical RecordData; "
            "edit Record.adc_gain and Record.baseline instead"
        )
    if formats is not None:
        raise TypeError("formats applies only to RecordData; edit Record.fmt instead")
    if kind not in (None, "physical", "digital"):
        raise ValueError("kind must be 'physical' or 'digital'")
    if layout not in (None, "uniform", "expanded"):
        raise ValueError("layout must be 'uniform' or 'expanded'")

    forms = {
        ("physical", "uniform"): "p_signal",
        ("digital", "uniform"): "d_signal",
        ("physical", "expanded"): "e_p_signal",
        ("digital", "expanded"): "e_d_signal",
    }
    available = [
        (form, field)
        for form, field in forms.items()
        if getattr(record, field) is not None
        and (kind is None or form[0] == kind)
        and (layout is None or form[1] == layout)
    ]
    if not available:
        raise ValueError("No loaded signal values match kind and layout")
    if len(available) > 1:
        raise ValueError("Multiple signal forms are loaded; specify kind and/or layout")
    (selected_kind, selected_layout), selected_field = available[0]

    path = os.fspath(path)
    archive_path = path if is_archive_path(path) else None
    if archive_path is not None and is_cloud_path(path):
        raise ValueError("Writing .wfdb archives to cloud storage is unsupported")
    stem = path[: -len(".wfdb")] if archive_path is not None else path
    write_dir, record_name = _split_path(stem)
    if not record_name or "." in record_name:
        raise ValueError("path must be a record stem without a file extension")
    check_cloud_write(write_dir, archive_path)

    model = _WriteModel.from_record(
        record, selected_field, selected_layout, signal_alignment
    )
    _write_model_and_annotations(
        model,
        record_name,
        write_dir,
        stem,
        archive_path,
        annotations,
        header_encoding=header_encoding,
    )


def wrsamp(
    record_name,
    fs,
    units,
    sig_name,
    p_signal=None,
    d_signal=None,
    e_p_signal=None,
    e_d_signal=None,
    samps_per_frame=None,
    fmt=None,
    adc_gain=None,
    baseline=None,
    comments=None,
    base_time=None,
    base_date=None,
    base_datetime=None,
    write_dir="",
    wfdb_archive=None,
    header_encoding="classic",
):
    """Write a single segment WFDB record with a header and any dat files.

    Parameters
    ----------
    record_name : str
        The string name of the WFDB record to be written (without any file
        extensions). Must not contain any "."
    fs : int, float
        The sampling frequency of the record.
    units : list
        A list of strings giving the units of each signal channel.
    sig_name : list, str
        A list of strings giving the signal name of each signal channel.
    p_signal : ndarray, optional
        An (MxN) 2d numpy array, where M is the signal length. Gives the
        physical signal values intended to be written. Either p_signal or
        d_signal must be set, but not both. If p_signal is set, this method will
        use it to perform analogue-digital conversion, writing the resultant
        digital values to the dat file(s). If fmt is set, gain and baseline must
        be set or unset together. If fmt is unset, gain and baseline must both
        be unset.
    d_signal : ndarray, optional
        An (MxN) 2d numpy array, where M is the signal length. Gives the
        digital signal values intended to be directly written to the dat
        file(s). The dtype must be an integer type. Either p_signal or d_signal
        must be set, but not both. In addition, if d_signal is set, fmt, gain
        and baseline must also all be set.
    e_p_signal : ndarray, optional
        The expanded physical conversion of the signal as a list of 1d numpy arrays.
    e_d_signal : ndarray, optional
        The expanded digital conversion of the signal as a list of 1d numpy arrays.
    samps_per_frame : int or list of ints, optional
        The total number of samples per frame.
    fmt : list, optional
        A list of strings giving the WFDB format of each file used to store each
        channel. Accepted formats are: '80','212','16','24', and '32'. There are
        other WFDB formats as given by the WFDB specification:
        https://github.com/wfdb/wfdb-spec/blob/v2.0.0/spec/encodings/signal-files.md
        but this library will not write (though it will read) those file types.
    adc_gain : list, optional
        A list of numbers specifying the ADC gain.
    baseline : list, optional
        A list of integers specifying the digital baseline.
    comments : list, optional
        A list of string comments to be written to the header file.
    base_time : datetime.time, optional
        The time of day at the beginning of the record.
    base_date : datetime.date, optional
        The date at the beginning of the record.
    base_datetime : datetime.datetime, optional
        The date and time at the beginning of the record, equivalent to
        setting both `base_date` and `base_time`.
    write_dir : str, optional
        The local directory or cloud URI in which to write the files.
    wfdb_archive : str, os.PathLike or WFDBArchive, optional
        Write the record into a .wfdb archive instead of writing separate
        files to `write_dir`. A path creates a new archive, replacing any
        existing archive at that path. A relative path is relative to
        `write_dir`. A WFDBArchive must be opened in write mode, and is left
        open.
    header_encoding : {"classic", "json"}, optional
        The encoding of the header file, as for ``write_record``.

    Returns
    -------
    N/A

    Notes
    -----
    This is a gateway function, written as a simple method to write WFDB record
    files using the most common parameters. Therefore not all WFDB fields can be
    set via this function.

    For more control over attributes, create a `Record` object, manually set its
    attributes, and call its `wrsamp` instance method. If you choose this more
    advanced method, see also the `set_defaults`, `set_d_features`, and
    `set_p_features` instance methods to help populate attributes.

    Examples
    --------
    >>> import wfdb
    >>> # Read part of a record from Physionet
    >>> signals, fields = wfdb.rdsamp('a103l', sampfrom=50000,
    ...                               sampto=51000, channels=[0, 1],
    ...                               pn_dir='challenge-2015/training')
    >>> # Write a local WFDB record (manually inserting fields)
    >>> wfdb.wrsamp('ecgrecord', fs=250, units=['mV', 'mV'],
    ...             sig_name=['I', 'II'], p_signal=signals, fmt=['16', '16'])
    >>> # Write the same record into a .wfdb archive
    >>> wfdb.wrsamp('ecgrecord', fs=250, units=['mV', 'mV'],
    ...             sig_name=['I', 'II'], p_signal=signals, fmt=['16', '16'],
    ...             wfdb_archive='ecgrecord.wfdb')

    """
    # Check for valid record name
    if _header._RECORD_NAME.fullmatch(record_name) is None:
        raise ValueError(f"record_name {_header._RECORD_NAME_RULE}")
    # Check input field combinations
    signal_list = [p_signal, d_signal, e_p_signal, e_d_signal]
    signals_set = sum(1 for var in signal_list if var is not None)
    if signals_set != 1:
        raise Exception(
            "Must provide one and only one input signal: p_signal, d_signal, e_p_signal, or e_d_signal"
        )
    if d_signal is not None or e_d_signal is not None:
        if fmt is None or adc_gain is None or baseline is None:
            raise Exception(
                "When using d_signal or e_d_signal, must also specify 'fmt', 'gain', and 'baseline' fields"
            )
    if (e_p_signal is not None or e_d_signal is not None) and samps_per_frame is None:
        raise Exception(
            "When passing e_p_signal or e_d_signal, you also need to specify samples per frame for each channel"
        )

    # If samps_per_frame is provided, check that it aligns as expected with the channels
    # in the signal
    if samps_per_frame:
        # Get the number of elements being passed in samps_per_frame
        samps_per_frame_length = (
            len(samps_per_frame) if isinstance(samps_per_frame, list) else 1
        )
        # Get properties of the signal being passed
        first_valid_signal = next(
            signal for signal in signal_list if signal is not None
        )
        if isinstance(first_valid_signal, np.ndarray):
            num_sig_channels = first_valid_signal.shape[1]
            channel_samples = [first_valid_signal.shape[0]] * first_valid_signal.shape[
                1
            ]
        elif isinstance(first_valid_signal, list):
            num_sig_channels = len(first_valid_signal)
            channel_samples = [len(channel) for channel in first_valid_signal]
        else:
            raise TypeError(
                "Unsupported signal format. Must be ndarray or list of lists."
            )
        # Check that the number of channels matches the number of samps_per_frame
        # entries
        if num_sig_channels != samps_per_frame_length:
            raise Exception(
                "When passing samps_per_frame, it must have the same number of entries as the signal has channels"
            )
        # Check that the number of frames is the same across all channels
        frames = [a / b for a, b in zip(channel_samples, samps_per_frame)]
        if len(set(frames)) > 1:
            raise Exception(
                "The number of samples in a channel divided by the corresponding samples_per_frame entry must be uniform"
            )

    # Create the Record object
    record = Record(
        record_name=record_name,
        p_signal=p_signal,
        d_signal=d_signal,
        e_p_signal=e_p_signal,
        e_d_signal=e_d_signal,
        samps_per_frame=samps_per_frame,
        fs=fs,
        fmt=fmt,
        units=units,
        sig_name=sig_name,
        adc_gain=adc_gain,
        baseline=baseline,
        comments=comments,
        base_time=base_time,
        base_date=base_date,
        base_datetime=base_datetime,
    )

    # Depending on which signal was used, set other required fields.
    if p_signal is not None:
        # Compute optimal fields to store the digital signal, carry out adc,
        # and set the fields.
        record.set_d_features(do_adc=1)
    elif d_signal is not None:
        # Use d_signal to set the fields directly
        record.set_d_features()
    elif e_p_signal is not None:
        # Compute optimal fields to store the digital signal, carry out adc,
        # and set the fields.
        record.set_d_features(do_adc=1, expanded=True)
    elif e_d_signal is not None:
        # Use e_d_signal to set the fields directly
        record.set_d_features(expanded=True)

    # Set default values of any missing field dependencies
    record.set_defaults()

    # Determine whether the signal is expanded
    if (e_d_signal or e_p_signal) is not None:
        expanded = True
    else:
        expanded = False

    # Write the record files - header and associated dat
    record.wrsamp(
        write_dir=write_dir,
        expanded=expanded,
        wfdb_archive=wfdb_archive,
        header_encoding=header_encoding,
    )


@deprecated_legacy_name("dl_database", "download_records")
def dl_database(
    db_dir,
    dl_dir,
    records="all",
    annotators="all",
    keep_subdirs=True,
    overwrite=False,
    version=None,
    verbose=True,
):
    """Download WFDB record (and optionally annotation) files from a PhysioNet database.

    The database must contain a 'RECORDS' file in its base directory which lists its
    WFDB records.

    Parameters
    ----------
    db_dir : str
        The PhysioNet database directory to download. eg. For database:
        'http://physionet.org/content/mitdb/', db_dir='mitdb'.
    dl_dir : str
        The full local directory path in which to download the files.
    records : list, 'all', optional
        A list of strings specifying the WFDB records to download. Leave
        as 'all' to download all records listed in the database's
        RECORDS file.
        eg. records=['test01_00s', test02_45s] for database:
        https://physionet.org/content/macecgdb/
    annotators : list, 'all', None, optional
        A list of strings specifying the WFDB annotation file types to
        download along with the record files. Is either None to skip
        downloading any annotations, 'all' to download all annotation
        types as specified by the ANNOTATORS file, or a list of strings
        which each specify an annotation extension.
        eg. annotators = ['anI'] for database:
        https://physionet.org/content/prcp/
    keep_subdirs : bool, optional
        Whether to keep the relative subdirectories of downloaded files
        as they are organized in PhysioNet (True), or to download all
        files into the same base directory (False).
    overwrite : bool, optional
        If True, all files are downloaded again, and each saved file is only
        replaced once its new copy is complete and checked. If False, a file
        that is already saved with the right content (checked against the
        database's checksum list) is skipped, a partly downloaded file is
        completed, and any other saved file is downloaded again in its place,
        which removes the saved file if the new download fails its checksum.
    version : str, optional
        PhysioNet database version. If None, use the latest version.
    verbose : bool, optional
        Print progress messages. Defaults to True for legacy callers.

    Returns
    -------
    N/A

    Notes
    -----
    Files are downloaded with the `physionet` package, two at a time, from the
    AWS open data mirror for open databases, and from PhysioNet for restricted
    ones, which can be downloaded after signing in with `physionet login`.
    Each file is checked against the database's checksum list, and which
    annotation files there are is found from that list. If the database index
    URL has been set to another server with `set_db_index_url`, files are
    downloaded from that server instead, comparing only their sizes when they
    are already saved.

    Examples
    --------
    >>> from contextlib import redirect_stdout
    >>> from io import StringIO
    >>> import wfdb
    >>> with redirect_stdout(StringIO()):
    ...     wfdb.dl_database('mitdb', './mitdb', records=['100'],
    ...                      annotators=['atr'])

    """
    _download_database(
        db_dir, dl_dir, records, annotators, keep_subdirs, overwrite, version, verbose
    )


def _download_database(
    db_dir, dl_dir, records, annotators, keep_subdirs, overwrite, version, verbose
):
    """Select and download the files of WFDB records in a PhysioNet database.

    This does the work of `dl_database` and `download_records`, with the same
    parameters as `dl_database`.

    Returns
    -------
    list of str
        The selected files, relative to the database directory.

    """
    db_dir = download._versioned_database_dir(db_dir, version)
    db_url = posixpath.join(download.PN_CONTENT_URL, db_dir) + "/"
    # Check if the database is valid
    _url.openurl(db_url, check_access=True)

    # Get the list of records
    record_list = download.get_record_list(db_dir, records)
    # Get the annotator extensions
    annotators = download.get_annotators(db_dir, annotators)
    # The files in the database, to check which annotation files there are
    # (None if the database index URL is not PhysioNet's)
    project_files = download._project_files(db_dir) if annotators else None

    # All files to download (relative to the database's home directory)
    all_files = []
    nested_records = []

    for rec in record_list:
        if verbose:
            print("Generating record list for: " + rec)
        # May be pointing to directory
        if rec.endswith("/"):
            nested_records += [
                posixpath.join(rec, sr)
                for sr in download.get_record_list(posixpath.join(db_dir, rec))
            ]
        else:
            nested_records.append(rec)

    for rec in nested_records:
        if verbose:
            print("Generating list of all files for: " + rec)
        # If MIT format, have to figure out all associated files
        all_files.append(rec + ".hea")
        dir_name, base_rec_name = os.path.split(rec)
        record = rdheader(base_rec_name, pn_dir=posixpath.join(db_dir, dir_name))

        # Single segment record
        if isinstance(record, Record):
            # Add all dat files of the segment
            for file in record.file_name if record.file_name else []:
                all_files.append(posixpath.join(dir_name, file))

        # Multi segment record
        else:
            for seg in record.seg_name:
                # Skip empty segments
                if seg == "~":
                    continue
                # Add the header
                all_files.append(posixpath.join(dir_name, seg + ".hea"))
                # Layout specifier has no dat files
                if seg.endswith("_layout"):
                    continue
                # Add all dat files of the segment
                rec_seg = rdheader(seg, pn_dir=posixpath.join(db_dir, dir_name))
                for file in rec_seg.file_name:
                    all_files.append(posixpath.join(dir_name, file))

        # Check whether the record has any requested annotation files
        if annotators is not None:
            for a in annotators:
                ann_file = rec + "." + a
                if project_files is not None:
                    if ann_file in project_files:
                        all_files.append(ann_file)
                    continue
                url = posixpath.join(download.config.db_index_url, db_dir, ann_file)
                try:
                    _url.openurl(url, check_access=True)
                    all_files.append(ann_file)
                except FileNotFoundError:
                    pass

    if download._physionet_uri(db_dir, "") is not None:
        if verbose:
            print("Downloading files...")
        download._download_files(
            db_dir, dl_dir, all_files, keep_subdirs, overwrite, verbose=verbose
        )
        if verbose:
            print("Finished downloading files")
        return all_files

    dl_inputs = [
        (
            os.path.split(file)[1],
            os.path.split(file)[0],
            db_dir,
            dl_dir,
            keep_subdirs,
            overwrite,
            verbose,
        )
        for file in all_files
    ]

    # Make any required local directories
    download.make_local_dirs(dl_dir, dl_inputs, keep_subdirs, verbose=verbose)

    if verbose:
        print("Downloading files...")
    # Create multiple processes to download files.
    # Limit to 2 connections to avoid overloading the server
    with multiprocessing.dummy.Pool(processes=2) as pool:
        pool.map(download.dl_pn_file, dl_inputs)
    if verbose:
        print("Finished downloading files")
    return all_files


def download_records(
    database: str,
    destination: str | os.PathLike[str],
    *,
    version: str | None = None,
    records: Sequence[str] | str = "all",
    annotators: Sequence[str] | str | None = None,
    keep_subdirs: bool = True,
    overwrite: bool = False,
    verbose: bool = False,
) -> list[Path]:
    """Download WFDB records and annotations from a PhysioNet database.

    This selects record headers, their referenced signal and segment files,
    and requested annotation files. The ``physionet`` package performs the
    actual downloads and checksum checks. Use ``physionet.download`` to
    download a whole project, including files unrelated to WFDB records.
    The legacy ``dl_database`` function remains available.

    Parameters
    ----------
    database : str
        PhysioNet database slug, optionally followed by a subdirectory with
        a ``RECORDS`` file.
    destination : str or os.PathLike
        Local directory in which to save the selected files.
    version : str, optional
        Database version. If None, use the latest version.
    records : sequence of str or str, optional
        Record names to download. A string names one record; ``"all"``
        selects all names in ``RECORDS``. Folder names ending in ``/`` are
        expanded recursively. Defaults to ``"all"``.
    annotators : sequence of str, str, or None, optional
        Annotation extensions to download. None (the default) skips
        annotations; ``"all"`` selects every extension in ``ANNOTATORS``.
    keep_subdirs : bool, optional
        Keep the database's subdirectory layout. Defaults to True.
    overwrite : bool, optional
        Download files again even if the saved copy matches its checksum.
        Defaults to False.
    verbose : bool, optional
        Print progress messages. Defaults to False.

    Returns
    -------
    list of pathlib.Path
        Absolute paths of the selected files, including files that were
        already present and checked. The list is empty if no records were
        selected. Files appear once, in selection order.

    """
    if isinstance(records, str):
        records = (
            download.list_records(database, version=version)
            if records == "all"
            else [records]
        )
    elif isinstance(records, Sequence) and all(
        isinstance(name, str) for name in records
    ):
        records = list(records)
    else:
        raise TypeError("records must be a string or sequence of strings")
    if annotators is None:
        pass
    elif isinstance(annotators, str):
        annotators = "all" if annotators == "all" else [annotators]
    elif isinstance(annotators, Sequence) and all(
        isinstance(name, str) for name in annotators
    ):
        annotators = list(annotators) or None
    else:
        raise TypeError("annotators must be a string or sequence of strings")
    if not records:
        return []
    expanded_records = []
    for name in records:
        if name.endswith("/"):
            folder = name.rstrip("/")
            nested = download.list_records(
                posixpath.join(database, folder), version=version
            )
            expanded_records.extend(posixpath.join(folder, item) for item in nested)
        else:
            expanded_records.append(name)
    if not expanded_records:
        return []
    selected_files = _download_database(
        database,
        os.fspath(destination),
        list(dict.fromkeys(expanded_records)),
        annotators,
        keep_subdirs,
        overwrite,
        version,
        verbose,
    )
    output_dir = Path(destination).resolve()
    return list(
        dict.fromkeys(
            output_dir / (name if keep_subdirs else posixpath.basename(name))
            for name in selected_files
        )
    )
