"""The function and method forms of writing RecordData agree."""

import datetime
import pickle
from pathlib import Path

import numpy as np
import pytest

import wfdb


def _same_written_bytes(tmp_path, data, **options):
    """Write the same basename through both public routes and compare files."""
    method_dir = tmp_path / "method"
    function_dir = tmp_path / "function"
    method_dir.mkdir()
    function_dir.mkdir()
    assert data.write(method_dir / "copy", **options) is None
    assert wfdb.write_record(function_dir / "copy", data, **options) is None
    method_files = {path.name: path.read_bytes() for path in method_dir.iterdir()}
    function_files = {path.name: path.read_bytes() for path in function_dir.iterdir()}
    assert function_files == method_files
    return function_dir / "copy"


@pytest.mark.parametrize("kind", ["physical", "digital"])
@pytest.mark.parametrize("layout", ["uniform", "expanded"])
def test_function_matches_method_for_single_segment(tmp_path, kind, layout):
    """The same selected values produce byte-identical files."""
    data = wfdb.read_signals(
        "sample-data/100", kind=kind, layout=layout, start=10, stop=18
    )
    _same_written_bytes(tmp_path, data)


def _dated_data(tmp_path):
    """Create a short digital record whose time can be edited."""
    path = tmp_path / "source"
    wfdb.write_signals(
        path,
        np.arange(8, dtype=np.int16).reshape(4, 2),
        fs=2,
        kind="digital",
        formats="16",
        channel_names=["I", "II"],
        units=["mV", "mV"],
        adc_gain=[200, 200],
        baseline=[0, 0],
        missing="none",
        base_date=datetime.date(2020, 5, 6),
        base_time=datetime.time(12, 0),
    )
    return wfdb.read_signals(path, kind="digital", layout="uniform")


@pytest.mark.parametrize("edit", ["select", "values", "channels", "comments", "time"])
def test_function_matches_method_after_each_edit(tmp_path, edit):
    """Every validated edit reaches the same write path."""
    data = _dated_data(tmp_path)
    if edit == "select":
        data = data.select(start=1, stop=3, channels=[1, 0])
    elif edit == "values":
        values = data.signals.values.copy()
        values[0, 0] += 1
        data = data.with_values(values)
    elif edit == "channels":
        data = data.with_channels(names=["Lead I", "Lead II"])
    elif edit == "comments":
        data = data.with_comments(["Reviewed"])
    else:
        data = data.shift_time(datetime.timedelta(days=3, microseconds=17))
    _same_written_bytes(tmp_path, data)


@pytest.mark.parametrize("conversion", ["physical", "digital"])
def test_function_matches_method_after_conversion(tmp_path, conversion):
    """The selected kind is taken from RecordData itself."""
    data = _dated_data(tmp_path)
    data = data.to_physical() if conversion == "physical" else data.to_digital()
    _same_written_bytes(tmp_path, data)


@pytest.mark.parametrize("alignment", ["aligned", "raw"])
def test_function_matches_method_for_skew(tmp_path, alignment):
    """Both entry points require the same explicit alignment choice."""
    data = wfdb.read_signals(
        "sample-data/test01_00s_skew",
        kind="digital",
        layout="uniform",
        signal_alignment=alignment,
        stop=20 if alignment == "aligned" else None,
    )
    with pytest.raises(ValueError, match="requires signal_alignment"):
        wfdb.write_record(tmp_path / "without_alignment", data)
    assert not (tmp_path / "without_alignment.hea").exists()
    _same_written_bytes(tmp_path, data, signal_alignment=alignment)


def test_function_matches_method_for_flattened_segments(tmp_path):
    """A combined multi-segment view is written as one record."""
    data = wfdb.read_signals(
        "sample-data/multi-segment/fixed1/v102s",
        kind="digital",
        layout="uniform",
        start=74996,
        stop=75004,
    )
    _same_written_bytes(tmp_path, data)


@pytest.mark.parametrize(
    "fixture", ["physical_uniform", "digital_expanded", "digital_multi_segment"]
)
def test_function_matches_method_for_old_pickles(tmp_path, fixture):
    """The wrapper also handles reads saved by wfdb 5.17.0."""
    path = Path(__file__).parent / "fixtures" / "signal_read_v5_17" / f"{fixture}.pkl"
    data = pickle.loads(path.read_bytes())
    _same_written_bytes(tmp_path, data)


def test_formats_and_missing_mask_use_same_validation(tmp_path):
    """A format override preserves digital gaps in both entry points."""
    source = tmp_path / "source"
    values = np.ma.array(
        np.array([[1], [2], [3]], dtype=np.int16),
        mask=[[False], [True], [False]],
    )
    wfdb.write_signals(
        source,
        values,
        fs=125,
        kind="digital",
        formats="16",
        channel_names=["I"],
        units=["mV"],
        adc_gain=[200],
        baseline=[0],
    )
    data = wfdb.read_signals(source, kind="digital", layout="uniform")
    written = _same_written_bytes(tmp_path, data, formats="24")
    restored = wfdb.read_signals(written, kind="digital", layout="uniform")
    np.testing.assert_array_equal(
        restored.signals.values.mask, data.signals.values.mask
    )
    np.testing.assert_array_equal(
        restored.signals.values.compressed(), data.signals.values.compressed()
    )


def test_future_read_record_write_record_round_trip(tmp_path):
    """The 6.0 pair will preserve selected digital values and logical metadata."""
    original = wfdb.read_signals(
        "sample-data/100",
        kind="digital",
        layout="uniform",
        start=10,
        stop=18,
    )
    destination = tmp_path / "copy"
    wfdb.write_record(destination, original)
    restored = wfdb.read_signals(destination, kind="digital", layout="uniform")
    np.testing.assert_array_equal(restored.signals.values, original.signals.values)
    np.testing.assert_array_equal(
        np.ma.getmaskarray(restored.signals.values),
        np.ma.getmaskarray(original.signals.values),
    )
    assert restored.metadata.n_frames == original.metadata.n_frames
    assert restored.metadata.n_signals == original.metadata.n_signals
    assert restored.metadata.fs == original.metadata.fs
    assert restored.metadata.signals == original.metadata.signals
    assert restored.metadata.comments == original.metadata.comments
    assert restored.metadata.base_date == original.metadata.base_date
    assert restored.metadata.base_time == original.metadata.base_time
    for actual, expected in zip(restored.metadata.channels, original.metadata.channels):
        assert (actual.storage.checksum - expected.storage.checksum) % 65536 == 0


def test_record_data_rejects_record_only_options_before_writing(tmp_path):
    """kind and layout choose a form only when writing a mutable Record."""
    data = wfdb.read_signals(
        "sample-data/100", kind="digital", layout="uniform", stop=4
    )
    for option in ({"kind": "digital"}, {"layout": "uniform"}):
        with pytest.raises(ValueError, match="apply only to Record"):
            wfdb.write_record(tmp_path / "wrong", data, **option)
    assert not (tmp_path / "wrong.hea").exists()
    with pytest.raises(TypeError, match="applies only to RecordData"):
        wfdb.write_record(tmp_path / "legacy", data.to_legacy_record(), formats="16")
    assert not (tmp_path / "legacy.hea").exists()
