"""Averages of the waveform around the annotations of a WFDB record."""

from __future__ import annotations

import copy
import math
from collections.abc import Collection
from dataclasses import dataclass

import numpy as np

from wfdb.io.annotation import Annotation, is_qrs
from wfdb.io.signal_values import ExpandedSignals, RecordData
from wfdb.processing._signal_quality import _require_real, _resolve_channel_keys
from wfdb.processing.beat_comparison import _label_store

__all__ = ["AverageBeat", "average_beats"]


@dataclass(frozen=True, eq=False, slots=True)
class AverageBeat:
    """The average waveform of one channel around the selected annotations.

    Attributes
    ----------
    times : ndarray of float
        Times of the window's samples relative to the annotation, in seconds.
    average : ndarray of float
        Average at each time, in the channel's physical units, or ``NaN``
        where no beat has a valid sample.
    n_beats : ndarray of int
        Number of beats included in the average at each time.
    units : str or None
        Physical units of ``average``, or ``None`` if unknown.
    """

    times: np.ndarray
    average: np.ndarray
    n_beats: np.ndarray
    units: str | None


def average_beats(
    record: RecordData,
    annotations: Annotation,
    *,
    start: float = -0.05,
    stop: float = 0.05,
    labels: str | Collection[str] | None = None,
) -> dict[str, AverageBeat]:
    """Average each channel over windows around the selected annotations.

    Averaging a waveform that recurs, such as a beat, reduces the noise that
    is not correlated with it.

    Parameters
    ----------
    record : RecordData
        Record from :func:`wfdb.read_record`.
    annotations : Annotation
        Annotations from :func:`wfdb.read_annotations`, with sample numbers
        relative to the start of ``record``. For a record that was read from a
        later ``start``, read them with the same ``start`` and
        ``relative_samples=True``.
    start, stop : float, optional
        First and last time of the window relative to each annotation, in
        seconds. Negative times are before the annotation. Both are rounded
        to the nearest sample of each channel, with halves rounded away from
        zero, and both ends are included.
    labels : str or collection of str, optional
        Symbols of the annotations to average over, such as ``"V"`` or
        ``["N", "V"]``. By default, all QRS (beat) annotations.

    Returns
    -------
    dict of str to AverageBeat
        Averages in record order (empty/duplicate names disambiguated).

    Raises
    ------
    TypeError
        If ``record`` is not a ``RecordData``, ``annotations`` is not an
        ``Annotation``, or ``labels`` contains something other than strings.
    ValueError
        If ``start`` is after ``stop``, a sampling frequency is invalid, or a
        digital record has no calibration to convert it to physical units.

    Notes
    -----
    The record and the annotations are not modified.

    A beat is left out of the average at the times where its window is outside
    the record, or where the channel's sample is missing, so ``n_beats`` can
    vary within the window and between channels.

    Annotation sample numbers are converted from the sampling frequency of the
    annotations to that of each channel, with the same rounding as ``start``
    and ``stop``. If the annotations have no sampling frequency, they are taken
    to be at the record's.

    Examples
    --------
    >>> import wfdb
    >>> from wfdb.processing import average_beats
    >>> record = wfdb.read_record("sample-data/100", layout="uniform")
    >>> annotations = wfdb.read_annotations("sample-data/100.atr")
    >>> beat = average_beats(record, annotations, start=-0.1, stop=0.1)["MLII"]
    >>> len(beat.times)
    73
    """
    if not isinstance(record, RecordData):
        raise TypeError(
            f"record must be a RecordData from read_record, got {type(record).__name__}"
        )
    if not isinstance(annotations, Annotation):
        raise TypeError(
            f"annotations must be an Annotation, got {type(annotations).__name__}"
        )
    start = _require_real(start, "start")
    stop = _require_real(stop, "stop")
    if start > stop:
        raise ValueError("start must not be after stop")
    fs = _require_real(record.metadata.fs, "fs", True)
    ann_fs = fs
    if annotations.fs is not None:
        ann_fs = _require_real(annotations.fs, "annotations.fs", True)
    samples = np.asarray(annotations.sample)[_selected(annotations, labels)]

    if record.signals.kind == "digital":
        record = record.to_physical()
    if isinstance(record.signals, ExpandedSignals):
        channels = record.signals.values
        samples_per_frame = record.signals.samples_per_frame
    else:
        channels = record.signals.values.T
        samples_per_frame = (1,) * record.metadata.n_signals

    signals = record.metadata.signals
    keys = _resolve_channel_keys([signal.name for signal in signals])
    result = {}
    for key, values, spf, signal in zip(keys, channels, samples_per_frame, signals):
        channel_fs = fs * spf
        centers = samples
        if channel_fs != ann_fs:
            # Multiply first so a rounded frequency ratio cannot shift a
            # half-sample position just below the rounding boundary.
            centers = _nearest_sample(samples * channel_fs / ann_fs)
        first, last = _nearest_sample(np.array([start, stop]) * channel_fs)
        offsets = np.arange(first, last + 1)
        average, n_beats = _average_windows(values, centers, offsets)
        result[key] = AverageBeat(offsets / channel_fs, average, n_beats, signal.units)
    return result


def _nearest_sample(positions: np.ndarray) -> np.ndarray:
    """Round to whole samples, with halves away from zero."""
    # Unlike floor(x + 0.5), this keeps a symmetric window symmetric
    return np.trunc(positions + np.copysign(0.5, positions)).astype(np.int64)


def _selected(
    annotations: Annotation, labels: str | Collection[str] | None
) -> np.ndarray:
    """Return a mask of the annotations with the given labels."""
    # Converting labels can reformat custom_labels, so work on a copy
    annotations = copy.copy(annotations)
    if labels is None:
        # is_qrs is indexed by WFDB code, not position in the symbol table
        return np.isin(_label_store(annotations), np.flatnonzero(is_qrs))
    wanted = {labels} if isinstance(labels, str) else set(labels)
    if not all(isinstance(label, str) for label in wanted):
        raise TypeError("labels must contain only strings")
    symbols = annotations.symbol
    if symbols is None:
        symbols = annotations.convert_label_attribute(
            "label_store", "symbol", inplace=False
        )
    return np.array([symbol in wanted for symbol in symbols], dtype=bool)


def _average_windows(
    values: np.ndarray, centers: np.ndarray, offsets: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Average the valid samples at each offset, and count them."""
    average = np.full(len(offsets), math.nan)
    n_beats = np.zeros(len(offsets), dtype=np.int64)
    # One offset at a time, so memory does not grow with the window
    for i, offset in enumerate(offsets):
        positions = centers + offset
        # A negative index would wrap to the end of the record
        inside = (positions >= 0) & (positions < len(values))
        found = values[positions[inside]]
        found = found[np.isfinite(found)]
        n_beats[i] = len(found)
        if len(found):
            average[i] = found.mean(dtype=np.float64)
    return average, n_beats
