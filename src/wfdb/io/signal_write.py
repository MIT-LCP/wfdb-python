"""Write new single-segment records from signal arrays."""

import os
from collections.abc import Sequence
from datetime import date, datetime, time

import numpy as np

from wfdb.io._signal import WRITABLE_FMTS
from wfdb.io.signal_values import (
    _digital_values_for_write,
    _validate_physical_values_for_write,
)


def _channels(values, kind, samples_per_frame):
    """Validate the array layout and return its channels and frame count."""
    if isinstance(values, np.ndarray):
        if values.ndim != 2:
            raise ValueError("uniform values must be a two-dimensional array")
        if samples_per_frame is not None:
            raise ValueError("samples_per_frame is only for expanded values")
        if not values.shape[0] or not values.shape[1]:
            raise ValueError("values must contain frames and channels")
        channels = (values[:, index] for index in range(values.shape[1]))
        expanded = False
        n_frames = values.shape[0]
        spf = None
    elif isinstance(values, (list, tuple)) and values:
        if samples_per_frame is None:
            raise ValueError("expanded values require samples_per_frame")
        if not isinstance(samples_per_frame, (list, tuple)) or len(
            samples_per_frame
        ) != len(values):
            raise ValueError("samples_per_frame must have one entry per channel")
        spf = tuple(samples_per_frame)
        if any(
            isinstance(count, (bool, np.bool_))
            or not isinstance(count, (int, np.integer))
            or count < 1
            for count in spf
        ):
            raise ValueError("samples_per_frame must contain positive integers")
        n_frames = None
        for array, count in zip(values, spf, strict=True):
            if not isinstance(array, np.ndarray) or array.ndim != 1:
                raise ValueError("expanded values must be one-dimensional arrays")
            if not len(array) or len(array) % count:
                raise ValueError(
                    "channel length must be a multiple of samples_per_frame"
                )
            frames = len(array) // count
            if n_frames is not None and frames != n_frames:
                raise ValueError("expanded channels must have the same frame count")
            n_frames = frames
        channels = iter(values)
        expanded = True
    else:
        raise ValueError("values must be a 2D array or a sequence of 1D arrays")

    arrays = tuple(channels)
    dtype_kind = "f" if kind == "physical" else "iu"
    if any(array.dtype.kind not in dtype_kind for array in arrays):
        raise ValueError(
            f"{kind} values must have {'floating' if kind == 'physical' else 'integer'} dtype"
        )
    return arrays, expanded, n_frames, spf


def _channel_field(value, count, name, *, allow_scalar=False):
    """Require one value per channel, optionally repeating a scalar."""
    if allow_scalar and isinstance(value, str):
        return [value] * count
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise TypeError(f"{name} must have one entry per channel")
    if len(value) != count:
        raise ValueError(f"{name} must have one entry per channel")
    return list(value)


def _legacy_write_signals(
    path,
    values,
    *,
    fs,
    kind,
    formats,
    channel_names,
    units,
    samples_per_frame=None,
    adc_gain=None,
    baseline=None,
    missing=None,
    base_date=None,
    base_time=None,
    comments=None,
) -> None:
    """Write a single-segment WFDB record from physical or digital arrays.

    A 2D array has one sample per channel per frame. A sequence of 1D arrays
    has expanded channels and requires ``samples_per_frame``. Storage formats
    and value kind are explicit; neither is inferred from the values. Physical
    NaN means missing, while digital masked arrays carry missing positions.
    Plain digital arrays require ``missing="none"``.

    Parameters
    ----------
    path : str or os.PathLike
        Destination record stem, writable cloud URI, or local ``.wfdb`` archive.
    values : ndarray or sequence of ndarray
        Uniform 2D values or one expanded 1D array per channel.
    fs : int or float
        Base sampling frequency, in frames per second.
    kind : {"physical", "digital"}
        Interpretation of the values. The input dtype must match this kind;
        physical values are converted to digital samples for storage.
    formats : str or sequence of str
        WFDB storage format for all channels or one per channel.
    channel_names, units : sequence of str
        Names and physical units of the channels. Names must be nonempty and
        unique. Supply new names when writing data read from a file with blank
        or duplicate names.
    samples_per_frame : sequence of int, optional
        Required for expanded values; rejected for uniform values.
    adc_gain : sequence of float, optional
        Positive gain per channel. Required for digital values. For physical
        values, supply it together with ``baseline`` or omit both to calculate
        calibration from the data. Separate chunks can get different calibration.
    baseline : sequence of int, optional
        Digital baseline per channel, paired with ``adc_gain``.
    missing : {"none"}, optional
        Required for plain digital arrays to declare that every value is valid.
        Omit for masked digital arrays and physical arrays. To supply a separate
        mask, pass ``np.ma.array(values, mask=mask)`` as ``values``. For expanded
        values with a mix of masked and plain channels, ``"none"`` declares
        only the plain channels to have no missing samples.
    base_date : datetime.date, optional
        Record's starting date.
    base_time : datetime.time, optional
        Record's starting time.
    comments : sequence of str, optional
        Header comments.

    Returns
    -------
    None
        The input arrays are not modified.
    """
    from wfdb.io.record import Record, write_record

    if kind not in ("physical", "digital"):
        raise ValueError("kind must be 'physical' or 'digital'")
    arrays, expanded, n_frames, spf = _channels(values, kind, samples_per_frame)
    n_channels = len(arrays)
    formats = _channel_field(formats, n_channels, "formats", allow_scalar=True)
    if any(fmt not in WRITABLE_FMTS for fmt in formats):
        raise ValueError("formats must contain writable WFDB formats")
    names = _channel_field(channel_names, n_channels, "channel_names")
    if any(not isinstance(name, str) or not name for name in names):
        raise ValueError("channel_names must contain nonempty strings")
    if len(set(names)) != n_channels:
        raise ValueError("channel_names must be unique")
    units = _channel_field(units, n_channels, "units")
    if any(not isinstance(unit, str) or not unit for unit in units):
        raise ValueError("units must contain nonempty strings")
    if (
        isinstance(fs, (bool, np.bool_))
        or not isinstance(fs, (int, float, np.integer, np.floating))
        or not np.isfinite(fs)
        or fs <= 0
    ):
        raise ValueError("fs must be a positive finite number")
    if base_date is not None and (
        not isinstance(base_date, date) or isinstance(base_date, datetime)
    ):
        raise TypeError("base_date must be a datetime.date")
    if base_time is not None and not isinstance(base_time, time):
        raise TypeError("base_time must be a datetime.time")
    if comments is not None:
        if not isinstance(comments, Sequence) or isinstance(comments, (str, bytes)):
            raise TypeError("comments must be a sequence of strings")
        comments = list(comments)
        if any(not isinstance(comment, str) for comment in comments):
            raise TypeError("comments must contain strings")

    if (adc_gain is None) != (baseline is None):
        raise ValueError("adc_gain and baseline must be provided together")
    if kind == "digital" and adc_gain is None:
        raise ValueError("digital values require adc_gain and baseline")
    if adc_gain is not None:
        adc_gain = _channel_field(adc_gain, n_channels, "adc_gain")
        baseline = _channel_field(baseline, n_channels, "baseline")
        if any(
            isinstance(gain, (bool, np.bool_))
            or not isinstance(gain, (int, float, np.integer, np.floating))
            or not np.isfinite(gain)
            or gain <= 0
            for gain in adc_gain
        ):
            raise ValueError("adc_gain must contain positive finite numbers")
        if any(
            isinstance(value, (bool, np.bool_))
            or not isinstance(value, (int, np.integer))
            or value < -(2**31)
            or value > 2**31 - 1
            for value in baseline
        ):
            raise ValueError("baseline must contain signed 32-bit integers")

    if kind == "physical":
        if missing is not None or any(
            isinstance(array, np.ma.MaskedArray) for array in arrays
        ):
            raise ValueError("physical values use NaN for missing samples")
        if any(np.any(np.isinf(array)) for array in arrays):
            raise ValueError("physical values cannot contain infinity")
    else:
        masked = [isinstance(array, np.ma.MaskedArray) for array in arrays]
        if all(masked):
            if missing is not None:
                raise ValueError("omit missing for masked digital arrays")
        elif missing != "none":
            raise ValueError('plain digital arrays require missing="none"')

    file_names = (
        ["signal.dat"] * n_channels
        if len(set(formats)) == 1
        else [f"channel_{index}.dat" for index in range(n_channels)]
    )
    record = Record(
        record_name="signal",
        fs=fs,
        n_sig=n_channels,
        sig_len=n_frames,
        sig_name=names,
        units=units,
        fmt=formats,
        file_name=file_names,
        samps_per_frame=list(spf) if expanded else None,
        adc_gain=adc_gain,
        baseline=baseline,
        base_date=base_date,
        base_time=base_time,
        comments=comments,
    )
    if kind == "digital":
        selected = (
            values
            if all(isinstance(array, np.ma.MaskedArray) for array in arrays)
            else (
                tuple(
                    array
                    if isinstance(array, np.ma.MaskedArray)
                    else np.ma.array(array, copy=False)
                    for array in values
                )
                if expanded
                else np.ma.array(values, copy=False)
            )
        )
        encoded = _digital_values_for_write(selected, formats, expanded)
        if expanded:
            record.e_d_signal = list(encoded)
        else:
            record.d_signal = encoded
    else:
        if expanded:
            record.e_p_signal = list(values)
        else:
            record.p_signal = values
        if adc_gain is not None:
            _validate_physical_values_for_write(
                values, formats, adc_gain, baseline, expanded
            )
        record.set_d_features(do_adc=True, expanded=expanded)
        if adc_gain is None:
            _validate_physical_values_for_write(
                values, formats, record.adc_gain, record.baseline, expanded
            )
        record.e_p_signal = None
        record.p_signal = None

    write_record(
        os.fspath(path),
        record,
        kind="digital",
        layout="expanded" if expanded else "uniform",
    )


def write_signals(
    path,
    values,
    *,
    fs,
    kind,
    formats,
    channel_names,
    units,
    samples_per_frame=None,
    adc_gain=None,
    baseline=None,
    missing=None,
    base_date=None,
    base_time=None,
    comments=None,
) -> None:
    """Write a single-segment WFDB record from physical or digital arrays.

    A 2D array has one sample per channel per frame. A sequence of 1D arrays
    has expanded channels and requires ``samples_per_frame``. Storage formats
    and value kind are explicit; neither is inferred from the values. Physical
    NaN means missing, while digital masked arrays carry missing positions.
    Plain digital arrays require ``missing="none"``.

    Parameters
    ----------
    path : str or os.PathLike
        Destination record stem, writable cloud URI, or local ``.wfdb`` archive.
    values : ndarray or sequence of ndarray
        Uniform 2D values or one expanded 1D array per channel.
    fs : int or float
        Base sampling frequency, in frames per second.
    kind : {"physical", "digital"}
        Interpretation of the values. The input dtype must match this kind;
        physical values are converted to digital samples for storage.
    formats : str or sequence of str
        WFDB storage format for all channels or one per channel.
    channel_names, units : sequence of str
        Names and physical units of the channels. Names must be nonempty and
        unique. Supply new names when writing data read from a file with blank
        or duplicate names.
    samples_per_frame : sequence of int, optional
        Required for expanded values; rejected for uniform values.
    adc_gain : sequence of float, optional
        Positive gain per channel. Required for digital values. For physical
        values, supply it together with ``baseline`` or omit both to calculate
        calibration from the data. Separate chunks can get different calibration.
    baseline : sequence of int, optional
        Digital baseline per channel, paired with ``adc_gain``.
    missing : {"none"}, optional
        Required for plain digital arrays to declare that every value is valid.
        Omit for masked digital arrays and physical arrays. To supply a separate
        mask, pass ``np.ma.array(values, mask=mask)`` as ``values``. For expanded
        values with a mix of masked and plain channels, ``"none"`` declares
        only the plain channels to have no missing samples.
    base_date : datetime.date, optional
        Record's starting date.
    base_time : datetime.time, optional
        Record's starting time.
    comments : sequence of str, optional
        Header comments.

    Returns
    -------
    None
        The input arrays are not modified.
    """
    from wfdb.io import _header
    from wfdb.io._cloud import check_cloud_write, is_cloud_path
    from wfdb.io._coreio import _split_path
    from wfdb.io.archive import is_archive_path
    from wfdb.io.record import _WriteModel

    if kind not in ("physical", "digital"):
        raise ValueError("kind must be 'physical' or 'digital'")
    arrays, expanded, n_frames, spf = _channels(values, kind, samples_per_frame)
    n_channels = len(arrays)
    formats = _channel_field(formats, n_channels, "formats", allow_scalar=True)
    if any(fmt not in WRITABLE_FMTS for fmt in formats):
        raise ValueError("formats must contain writable WFDB formats")
    names = _channel_field(channel_names, n_channels, "channel_names")
    if any(not isinstance(name, str) or not name for name in names):
        raise ValueError("channel_names must contain nonempty strings")
    if len(set(names)) != n_channels:
        raise ValueError("channel_names must be unique")
    units = _channel_field(units, n_channels, "units")
    if any(not isinstance(unit, str) or not unit for unit in units):
        raise ValueError("units must contain nonempty strings")
    if (
        isinstance(fs, (bool, np.bool_))
        or not isinstance(fs, (int, float, np.integer, np.floating))
        or not np.isfinite(fs)
        or fs <= 0
    ):
        raise ValueError("fs must be a positive finite number")
    if base_date is not None and (
        not isinstance(base_date, date) or isinstance(base_date, datetime)
    ):
        raise TypeError("base_date must be a datetime.date")
    if base_time is not None and not isinstance(base_time, time):
        raise TypeError("base_time must be a datetime.time")
    if comments is not None:
        if not isinstance(comments, Sequence) or isinstance(comments, (str, bytes)):
            raise TypeError("comments must be a sequence of strings")
        comments = list(comments)
        if any(not isinstance(comment, str) for comment in comments):
            raise TypeError("comments must contain strings")

    if (adc_gain is None) != (baseline is None):
        raise ValueError("adc_gain and baseline must be provided together")
    if kind == "digital" and adc_gain is None:
        raise ValueError("digital values require adc_gain and baseline")
    if adc_gain is not None:
        adc_gain = _channel_field(adc_gain, n_channels, "adc_gain")
        baseline = _channel_field(baseline, n_channels, "baseline")
        if any(
            isinstance(gain, (bool, np.bool_))
            or not isinstance(gain, (int, float, np.integer, np.floating))
            or not np.isfinite(gain)
            or gain <= 0
            for gain in adc_gain
        ):
            raise ValueError("adc_gain must contain positive finite numbers")
        if any(
            isinstance(value, (bool, np.bool_))
            or not isinstance(value, (int, np.integer))
            or value < -(2**31)
            or value > 2**31 - 1
            for value in baseline
        ):
            raise ValueError("baseline must contain signed 32-bit integers")

    if kind == "physical":
        if missing is not None or any(
            isinstance(array, np.ma.MaskedArray) for array in arrays
        ):
            raise ValueError("physical values use NaN for missing samples")
        if any(np.any(np.isinf(array)) for array in arrays):
            raise ValueError("physical values cannot contain infinity")
    else:
        masked = [isinstance(array, np.ma.MaskedArray) for array in arrays]
        if all(masked):
            if missing is not None:
                raise ValueError("omit missing for masked digital arrays")
        elif missing != "none":
            raise ValueError('plain digital arrays require missing="none"')

    file_names = (
        ["signal.dat"] * n_channels
        if len(set(formats)) == 1
        else [f"channel_{index}.dat" for index in range(n_channels)]
    )
    if kind == "digital":
        selected = (
            values
            if all(isinstance(array, np.ma.MaskedArray) for array in arrays)
            else (
                tuple(
                    array
                    if isinstance(array, np.ma.MaskedArray)
                    else np.ma.array(array, copy=False)
                    for array in values
                )
                if expanded
                else np.ma.array(values, copy=False)
            )
        )
        output = _digital_values_for_write(selected, formats, expanded)
    else:
        if adc_gain is not None:
            _validate_physical_values_for_write(
                values, formats, adc_gain, baseline, expanded
            )
        output = values

    present = {"file_name", "fmt", "sig_name", "units"}
    if expanded:
        present.add("samps_per_frame")
    if adc_gain is not None:
        present.update(("adc_gain", "baseline"))
    channels = []
    for index in range(n_channels):
        fields = dict.fromkeys(_header.SIGNAL_SPECS.index)
        fields.update(
            file_name=file_names[index],
            fmt=formats[index],
            sig_name=names[index],
            units=units[index],
            samps_per_frame=spf[index] if expanded else None,
            adc_gain=adc_gain[index] if adc_gain is not None else None,
            baseline=baseline[index] if baseline is not None else None,
        )
        channels.append(_header._ParsedSignalLine(**fields))
    snapshot = _header._SignalFieldSnapshot(
        n_channels, tuple(channels), frozenset(present)
    )
    model = _WriteModel(
        values=tuple(output) if expanded else output,
        field=("e_" if expanded else "")
        + ("p_signal" if kind == "physical" else "d_signal"),
        layout="expanded" if expanded else "uniform",
        channels=snapshot,
        record_fields=(
            ("fs", fs),
            ("sig_len", n_frames),
            ("base_date", base_date),
            ("base_time", base_time),
            ("comments", tuple(comments) if comments is not None else None),
        ),
        encoder_signal_fields=(),
        skew=None,
        from_segments=False,
    )
    destination = os.fspath(path)
    archive_path = destination if is_archive_path(destination) else None
    if archive_path is not None and is_cloud_path(destination):
        raise ValueError("Writing .wfdb archives to cloud storage is unsupported")
    stem = destination[: -len(".wfdb")] if archive_path is not None else destination
    write_dir, name = _split_path(stem)
    if not name or "." in name:
        raise ValueError("path must be a record stem without a file extension")
    check_cloud_write(write_dir, archive_path)

    def validate_inferred_calibration(prepared):
        _validate_physical_values_for_write(
            values, formats, prepared.adc_gain, prepared.baseline, expanded
        )

    model.write(
        name,
        write_dir,
        archive_path,
        after_features=validate_inferred_calibration
        if kind == "physical" and adc_gain is None
        else None,
    )
