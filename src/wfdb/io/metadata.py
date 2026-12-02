"""Immutable descriptions of the logical data held by a Record."""

import datetime
import operator
from dataclasses import dataclass
from typing import Literal

from wfdb.io import _header


@dataclass(frozen=True)
class LogicalSignalMetadata:
    """Describe one channel in the current Record view.

    These fields come from the current mutable Record attributes. Current
    file and encoding declarations are available through ``channels`` on
    ``RecordMetadata``. The original values in the source file are available
    through ``Record.source_header``.
    """

    name: str | None
    units: str | None
    adc_gain: float | None
    baseline: int | None


@dataclass(frozen=True)
class SignalStorageMetadata:
    """Describe one channel's current storage declarations on a Record.

    These values come from mutable Record fields and use the same names as
    their counterparts on ``SignalHeader``. They may differ from the source
    header and from the layout chosen by a future write. In particular,
    ``samples_per_frame`` is the declared source-frame grouping, even when
    the only loaded array is uniform with one value per frame. Source skew
    is intentionally omitted: the public ``Record.skew`` field can describe
    either raw values or skew already applied during reading.
    """

    file_name: str | None
    format: str | None
    samples_per_frame: int | None
    byte_offset: int | None
    adc_res: int | None
    adc_zero: int | None
    init_value: int | None
    checksum: int | None
    block_size: int | None


@dataclass(frozen=True)
class ChannelMetadata:
    """Group the logical and current storage fields for one channel."""

    logical: LogicalSignalMetadata
    storage: SignalStorageMetadata


@dataclass(frozen=True)
class RecordMetadata:
    """Describe the current logical view of a single Record.

    This is a snapshot, not a second mutable owner of record state. Selected
    reads describe the returned frames and channels. Counts come from the
    mutable ``n_sig`` and ``sig_len`` attributes, not array shapes. All loaded
    signal forms are listed in ``loaded_forms``; it is empty for header-only
    records. ``signals`` is ``None`` when the channel count is unknown or invalid,
    or the channel attribute lists are temporarily inconsistent.
    ``channels`` groups the current logical and storage declarations by channel.
    It is ``None`` if any per-channel list is temporarily inconsistent or an
    integer storage field contains a non-integer value, including a whole-number
    float. These storage declarations do not necessarily describe the source
    file or a future write. Skew is excluded because the legacy ``Record.skew``
    value does not distinguish raw from already aligned loaded samples.
    """

    record_name: str | None
    n_signals: int | None
    n_frames: int | None
    fs: float | int | None
    base_time: datetime.time | None
    base_date: datetime.date | None
    comments: tuple[str, ...] | None
    signals: tuple[LogicalSignalMetadata, ...] | None
    loaded_forms: tuple[
        Literal[
            "physical_uniform",
            "digital_uniform",
            "physical_expanded",
            "digital_expanded",
        ],
        ...,
    ]
    channels: tuple[ChannelMetadata, ...] | None = None

    @property
    def base_datetime(self) -> datetime.datetime | None:
        """Return the view's starting date and time when both are present."""
        if self.base_date is None or self.base_time is None:
            return None
        return datetime.datetime.combine(self.base_date, self.base_time)


_SIGNAL_FIELDS = (
    "sig_name",
    "units",
    "adc_gain",
    "baseline",
)

_VALUE_FIELDS = {
    "p_signal": "physical_uniform",
    "d_signal": "digital_uniform",
    "e_p_signal": "physical_expanded",
    "e_d_signal": "digital_expanded",
}


def _plain_int(value) -> int | None:
    """Return a Python int for a valid integer-valued channel field."""
    return None if value is None else operator.index(value)


def _from_record(record) -> RecordMetadata:
    """Take a snapshot of the current logical Record attributes."""
    loaded_forms = tuple(
        form
        for field, form in _VALUE_FIELDS.items()
        if getattr(record, field) is not None
    )

    try:
        n_signals = None if record.n_sig is None else operator.index(record.n_sig)
    except TypeError:
        n_signals = None
    if isinstance(record.n_sig, bool) or (n_signals is not None and n_signals < 0):
        n_signals = None

    signals = None
    channels = None
    if n_signals is not None:
        try:
            snapshot = _header._capture_signal_fields(record, _SIGNAL_FIELDS, n_signals)
            signals = tuple(
                LogicalSignalMetadata(
                    name=channel.sig_name,
                    units=channel.units,
                    adc_gain=channel.adc_gain,
                    baseline=channel.baseline,
                )
                for channel in snapshot.channels
            )
        except (IndexError, KeyError, TypeError, ValueError):
            signals = None
        if signals is not None:
            try:
                snapshot = _header._capture_signal_fields(
                    record, _header.SIGNAL_SPECS.index, n_signals
                )
                channels = tuple(
                    ChannelMetadata(
                        logical=signals[index],
                        storage=SignalStorageMetadata(
                            file_name=signal.file_name,
                            format=signal.fmt,
                            samples_per_frame=_plain_int(signal.samps_per_frame),
                            byte_offset=_plain_int(signal.byte_offset),
                            adc_res=_plain_int(signal.adc_res),
                            adc_zero=_plain_int(signal.adc_zero),
                            init_value=_plain_int(signal.init_value),
                            checksum=_plain_int(signal.checksum),
                            block_size=_plain_int(signal.block_size),
                        ),
                    )
                    for index, signal in enumerate(snapshot.channels)
                )
            except (IndexError, KeyError, TypeError, ValueError):
                channels = None

    comments = record.comments
    if isinstance(comments, str):
        comments = (comments,)
    elif comments is not None:
        comments = tuple(comments)

    return RecordMetadata(
        record_name=record.record_name,
        n_signals=n_signals,
        n_frames=record.sig_len,
        fs=record.fs,
        base_time=record.base_time,
        base_date=record.base_date,
        comments=comments,
        signals=signals,
        loaded_forms=loaded_forms,
        channels=channels,
    )
