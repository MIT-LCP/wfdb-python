"""Validated shifts of a selected RecordData timestamp."""

import datetime
from dataclasses import replace

import numpy as np
import pytest

import wfdb
from wfdb.io._read_model import _metadata_for_view
from wfdb.io.signal_values import _from_read_model, _from_record


def _timestamped_record(tmp_path, *, base_date, base_time):
    """Write a small record with a known start and no identifying comment."""
    path = tmp_path / "source"
    wfdb.write_signals(
        path,
        np.arange(4, dtype=np.int16).reshape(4, 1),
        fs=2,
        kind="digital",
        formats="16",
        channel_names=["I"],
        units=["mV"],
        adc_gain=[200],
        baseline=[0],
        missing="none",
        base_date=base_date,
        base_time=base_time,
        comments=["Reviewed"],
    )
    return path


@pytest.mark.parametrize("kind", ["physical", "digital"])
@pytest.mark.parametrize("layout", ["uniform", "expanded"])
def test_complete_timestamp_shift_round_trips_and_keeps_source(tmp_path, kind, layout):
    """The written header contains the shifted microsecond time, not the source."""
    source_date = datetime.date(2020, 5, 6)
    source_time = datetime.time(23, 59, 59, 123456)
    path = _timestamped_record(tmp_path, base_date=source_date, base_time=source_time)
    read = wfdb.read_signals(path, kind=kind, layout=layout)
    delta = datetime.timedelta(days=3, seconds=2, microseconds=654321)
    shifted = read.shift_time(delta)
    expected = datetime.datetime.combine(source_date, source_time) + delta

    assert shifted.metadata.base_datetime == expected
    assert shifted.source_header == read.source_header
    assert shifted.source_header.base_datetime == datetime.datetime.combine(
        source_date, source_time
    )
    assert shifted.source_selection == read.source_selection
    assert shifted.metadata.comments == read.metadata.comments
    source_arrays = (
        read.signals.values if layout == "expanded" else (read.signals.values,)
    )
    shifted_arrays = (
        shifted.signals.values if layout == "expanded" else (shifted.signals.values,)
    )
    for original, result in zip(source_arrays, shifted_arrays):
        np.testing.assert_array_equal(result, original)
        assert not np.shares_memory(result, original)
        if kind == "digital":
            np.testing.assert_array_equal(
                np.ma.getmaskarray(result), np.ma.getmaskarray(original)
            )

    destination = tmp_path / "shifted"
    shifted.write(destination)
    header_text = destination.with_suffix(".hea").read_text()
    assert "06/05/2020" not in header_text
    assert "23:59:59.123456" not in header_text
    restored = wfdb.read_signals(destination, kind=kind, layout=layout)
    assert restored.metadata.base_datetime == expected


def test_time_only_shift_wraps_and_ignores_whole_days(tmp_path):
    """No calendar date is invented when a clock time crosses midnight."""
    path = _timestamped_record(
        tmp_path, base_date=None, base_time=datetime.time(23, 30, 0, 123456)
    )
    read = wfdb.read_signals(path, kind="digital", layout="uniform")
    shifted = read.shift_time(datetime.timedelta(days=-3, hours=2))
    assert shifted.metadata.base_date is None
    assert shifted.metadata.base_time == datetime.time(1, 30, 0, 123456)
    assert shifted.source_header.base_time == datetime.time(23, 30, 0, 123456)
    assert read.shift_time(datetime.timedelta(days=10)).metadata.base_time == (
        read.metadata.base_time
    )
    shifted.write(tmp_path / "shifted")
    restored = wfdb.read_signals(tmp_path / "shifted", kind="digital", layout="uniform")
    assert restored.metadata.base_date is None
    assert restored.metadata.base_time == shifted.metadata.base_time


def test_shift_copies_digital_missing_mask_and_prior_edits(tmp_path):
    """A time change keeps current sample edits without sharing their mask."""
    path = _timestamped_record(
        tmp_path, base_date=datetime.date(2020, 5, 6), base_time=datetime.time(12)
    )
    read = wfdb.read_signals(path, kind="digital", layout="uniform")
    mask = np.zeros(read.signals.values.shape, dtype=bool)
    mask[1, 0] = True
    edited = read.with_values(np.ma.array(read.signals.values, mask=mask))
    shifted = edited.shift_time(datetime.timedelta(hours=1))
    np.testing.assert_array_equal(shifted.signals.values.mask, mask)
    assert not np.shares_memory(shifted.signals.values.mask, edited.signals.values.mask)
    assert shifted._edited_values
    shifted.signals.values.mask[1, 0] = False
    assert edited.signals.values.mask[1, 0]


def _date_only_view(read, date):
    """Make a partial timestamp view; WFDB files require time before date."""
    model = read._model
    fields = replace(
        model.selected_header.record_fields, base_date=date, base_time=None
    )
    header = replace(model.selected_header, record_fields=fields)
    metadata = _metadata_for_view(
        fields,
        header.signals,
        header.comments,
        model.kind,
        "uniform",
    )
    return _from_read_model(replace(model, selected_header=header, metadata=metadata))


def test_date_only_accepts_whole_days_and_checks_range(tmp_path):
    """Date-only views cannot interpret a sub-day shift."""
    path = _timestamped_record(
        tmp_path, base_date=datetime.date(2020, 5, 6), base_time=datetime.time(0)
    )
    read = wfdb.read_signals(path, kind="physical", layout="uniform")
    date_only = _date_only_view(read, datetime.date(2020, 5, 6))
    shifted = date_only.shift_time(datetime.timedelta(days=-3))
    assert shifted.metadata.base_date == datetime.date(2020, 5, 3)
    assert shifted.metadata.base_time == datetime.time(0)
    shifted.write(tmp_path / "date_only")
    restored = wfdb.read_signals(
        tmp_path / "date_only", kind="physical", layout="uniform"
    )
    assert restored.metadata.base_date == datetime.date(2020, 5, 3)
    assert restored.metadata.base_time == datetime.time(0)
    with pytest.raises(ValueError, match="whole days only"):
        date_only.shift_time(datetime.timedelta(hours=1))
    at_limit = _date_only_view(read, datetime.date(9999, 12, 31))
    with pytest.raises(ValueError, match="outside years 1 to 9999"):
        at_limit.shift_time(datetime.timedelta(days=1))


def test_missing_time_bad_delta_and_full_date_overflow(tmp_path):
    """Invalid shifts fail when called and leave the original unchanged."""
    read = wfdb.read_signals(
        "sample-data/100", kind="physical", layout="uniform", stop=4
    )
    with pytest.raises(ValueError, match="without a base date or time"):
        read.shift_time(datetime.timedelta(days=1))
    with pytest.raises(TypeError, match="datetime.timedelta"):
        read.shift_time(3600)
    path = _timestamped_record(
        tmp_path,
        base_date=datetime.date(9999, 12, 31),
        base_time=datetime.time(23, 59, 59),
    )
    dated = wfdb.read_signals(path, kind="physical", layout="uniform")
    with pytest.raises(ValueError, match="outside years 1 to 9999"):
        dated.shift_time(datetime.timedelta(seconds=2))
    assert dated.metadata.base_date == datetime.date(9999, 12, 31)


@pytest.mark.parametrize(
    "target", [datetime.date(2100, 1, 1), datetime.date(1500, 1, 1)]
)
def test_shifted_distant_dates_write_and_make_dataframe_indexes(tmp_path, target):
    """De-identified dates outside pandas' nanosecond range remain usable."""
    source = datetime.datetime(2020, 5, 6, 12, 0, 0)
    path = _timestamped_record(
        tmp_path, base_date=source.date(), base_time=source.time()
    )
    read = wfdb.read_signals(path, kind="digital", layout="uniform")
    delta = datetime.datetime.combine(target, source.time()) - source
    shifted = read.shift_time(delta)
    shifted.write(tmp_path / "shifted")
    restored = wfdb.read_signals(tmp_path / "shifted", kind="digital", layout="uniform")
    assert restored.metadata.base_date == target
    chunks = list(wfdb.iter_dataframes(tmp_path / "shifted", 2))
    assert chunks[0].index[0].to_pydatetime() == datetime.datetime.combine(
        target, source.time()
    )
    assert all(
        chunk.index.unit == ("us" if target.year < 1677 else "ns") for chunk in chunks
    )


def test_legacy_backed_record_data_can_shift_time(tmp_path):
    """The compatibility adapter retains provenance and uses current arrays."""
    path = _timestamped_record(
        tmp_path, base_date=datetime.date(2020, 5, 6), base_time=datetime.time(12)
    )
    modern = wfdb.read_signals(path, kind="digital", layout="uniform")
    legacy = _from_record(modern.to_legacy_record(), "digital", False)
    assert legacy._model is None
    shifted = legacy.shift_time(datetime.timedelta(days=1))
    assert shifted._model is None
    assert shifted.source_header == legacy.source_header
    assert shifted.metadata.base_date == datetime.date(2020, 5, 7)
    assert not np.shares_memory(shifted.signals.values, legacy.signals.values)
