"""Immutable descriptions of the logical data held by a Record."""

import datetime
from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class LogicalSignalMetadata:
    """Describe one channel in the current Record view.

    These fields come from the current mutable Record attributes. File names,
    encoding formats, and source skew belong to the source header instead.
    ``samples_per_frame`` describes the returned values when loaded: one for
    uniform arrays, or the per-channel count for expanded arrays.
    """

    name: str | None
    units: str | None
    samples_per_frame: int | None
    adc_gain: float | None
    baseline: int | None


@dataclass(frozen=True)
class RecordMetadata:
    """Describe the current logical view of a single Record.

    This is a snapshot, not a second mutable owner of record state. Selected
    reads describe the returned frames and channels. ``value_kind`` and
    ``value_layout`` are ``None`` when no signal values are loaded. ``signals`` is
    ``None`` when the Record's channel count is unknown.
    """

    record_name: str | None
    n_signals: int | None
    n_frames: int | None
    fs: float | int | None
    base_time: datetime.time | None
    base_date: datetime.date | None
    comments: tuple[str, ...] | None
    signals: tuple[LogicalSignalMetadata, ...] | None
    value_kind: Literal["physical", "digital"] | None
    value_layout: Literal["uniform", "expanded"] | None

    @property
    def base_datetime(self) -> datetime.datetime | None:
        """Return the view's starting date and time when both are present."""
        if self.base_date is None or self.base_time is None:
            return None
        return datetime.datetime.combine(self.base_date, self.base_time)


_SIGNAL_FIELDS = (
    "sig_name",
    "units",
    "samps_per_frame",
    "adc_gain",
    "baseline",
)

_VALUE_FIELDS = {
    "p_signal": ("physical", "uniform"),
    "d_signal": ("digital", "uniform"),
    "e_p_signal": ("physical", "expanded"),
    "e_d_signal": ("digital", "expanded"),
}


def _from_record(record) -> RecordMetadata:
    """Take a snapshot of the current logical Record attributes."""
    loaded = [name for name in _VALUE_FIELDS if getattr(record, name) is not None]
    if len(loaded) > 1:
        raise ValueError(f"Record has multiple loaded signal fields: {loaded}")
    value_kind, value_layout = _VALUE_FIELDS[loaded[0]] if loaded else (None, None)

    n_signals = record.n_sig
    signals = None
    if n_signals is not None:
        fields = {name: getattr(record, name) for name in _SIGNAL_FIELDS}
        for name, values in fields.items():
            if values is not None and len(values) != n_signals:
                raise ValueError(
                    f"{name} has {len(values)} values; expected {n_signals}"
                )

        def channel_value(name, index):
            values = fields[name]
            return None if values is None else values[index]

        signals = tuple(
            LogicalSignalMetadata(
                name=channel_value("sig_name", channel),
                units=channel_value("units", channel),
                samples_per_frame=(
                    1
                    if value_layout == "uniform"
                    else channel_value("samps_per_frame", channel)
                ),
                adc_gain=channel_value("adc_gain", channel),
                baseline=channel_value("baseline", channel),
            )
            for channel in range(n_signals)
        )

    return RecordMetadata(
        record_name=record.record_name,
        n_signals=n_signals,
        n_frames=record.sig_len,
        fs=record.fs,
        base_time=record.base_time,
        base_date=record.base_date,
        comments=None if record.comments is None else tuple(record.comments),
        signals=signals,
        value_kind=value_kind,
        value_layout=value_layout,
    )
