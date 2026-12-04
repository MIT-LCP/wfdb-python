"""Validated edits to loaded RecordData values and selections."""

import pickle
from pathlib import Path

import numpy as np
import pytest

import wfdb


@pytest.mark.parametrize("kind", ["physical", "digital"])
@pytest.mark.parametrize("layout", ["uniform", "expanded"])
def test_select_uses_current_values_and_preserves_source(kind, layout):
    """A second selection copies edits and keeps source coordinates."""
    path = "sample-data/mixedsignals"
    read = wfdb.read_signals(
        path,
        layout=layout,
        kind=kind,
        start=10,
        stop=20,
        channels=[0, 3],
    )
    if layout == "uniform":
        read.signals.values[2, 1] = 7
    else:
        read.signals.values[1][4] = 7
    selected = read.select(start=2, stop=6, channels=[1, 0])
    assert selected.source_header == read.source_header
    assert selected.source_selection == wfdb.io.SourceSelection(12, 16, (3, 0))
    assert selected.metadata.n_frames == 4
    assert selected.metadata.n_signals == 2
    assert [signal.name for signal in selected.metadata.signals] == [
        read.metadata.signals[1].name,
        read.metadata.signals[0].name,
    ]
    assert selected.metadata.channels[0].storage.checksum is not None
    direct = wfdb.read_signals(
        path,
        layout=layout,
        kind=kind,
        start=12,
        stop=16,
        channels=[3, 0],
    )
    actual = (
        selected.signals.values if layout == "expanded" else (selected.signals.values,)
    )
    expected = (
        direct.signals.values if layout == "expanded" else (direct.signals.values,)
    )
    original_arrays = (
        read.signals.values if layout == "expanded" else (read.signals.values,)
    )
    for left, right in zip(actual, expected):
        assert not np.shares_memory(left, right)
        assert all(not np.shares_memory(left, original) for original in original_arrays)
    if layout == "uniform":
        assert actual[0][0, 0] == 7
    else:
        assert actual[0][0] == 7


def test_select_rebases_flattened_segments():
    """Combined segment offsets follow the newly selected view."""
    read = wfdb.read_signals(
        "sample-data/multi-segment/fixed1/v102s",
        layout="uniform",
        kind="digital",
        start=74996,
        stop=75004,
    )
    selected = read.select(start=2, stop=6, channels=[1, 0])
    assert selected.source_selection.start == 74998
    assert selected.source_selection.stop == 75002
    assert [
        (part.name, part.start, part.stop) for part in selected.source_segments
    ] == [
        ("v102s_1", 0, 2),
        ("v102s_2", 2, 4),
    ]
    direct = wfdb.read_signals(
        "sample-data/multi-segment/fixed1/v102s",
        layout="uniform",
        kind="digital",
        start=74998,
        stop=75002,
        channels=[1, 0],
    )
    assert selected.metadata == direct.metadata
    np.testing.assert_array_equal(selected.signals.values, direct.signals.values)


def test_flattened_physical_selection_keeps_absent_digital_declarations():
    """Flattened physical metadata matches the direct multi-segment read."""
    path = "sample-data/multi-segment/041s/041s"
    selected = wfdb.read_signals(
        path, layout="uniform", kind="physical", start=10, stop=20
    ).select(start=2, stop=6)
    direct = wfdb.read_signals(
        path, layout="uniform", kind="physical", start=12, stop=16
    )
    assert selected.metadata == direct.metadata
    assert selected.metadata.channels[0].storage.checksum is None
    assert selected.to_digital().metadata == direct.to_digital().metadata


def test_fixed_layout_selection_updates_source_signal_header():
    """A selection starting in a later segment names that segment's header."""
    path = "sample-data/multi-segment/fixed1/v102s"
    read = wfdb.read_signals(
        path, layout="uniform", kind="digital", start=74996, stop=75004
    )
    selected = read.select(start=5, stop=8)
    direct = wfdb.read_signals(
        path, layout="uniform", kind="digital", start=75001, stop=75004
    )
    assert selected.source_signal_header == direct.source_signal_header
    assert selected.source_signal_header.record_name == "v102s_2"
    assert selected.metadata == direct.metadata


@pytest.mark.parametrize("kind", ["physical", "digital"])
@pytest.mark.parametrize("layout", ["uniform", "expanded"])
def test_select_matches_direct_read_metadata_and_values(tmp_path, kind, layout):
    """Selecting a read reproduces a directly selected source window."""
    path = "sample-data/100"
    selected = wfdb.read_signals(
        path, kind=kind, layout=layout, start=10, stop=20
    ).select(start=2, stop=6, channels=[1, 0])
    direct = wfdb.read_signals(
        path, kind=kind, layout=layout, start=12, stop=16, channels=[1, 0]
    )
    assert selected.metadata == direct.metadata
    assert selected.source_selection == direct.source_selection
    assert selected.source_header == direct.source_header
    actual = (
        selected.signals.values if layout == "expanded" else (selected.signals.values,)
    )
    expected = (
        direct.signals.values if layout == "expanded" else (direct.signals.values,)
    )
    for left, right in zip(actual, expected):
        np.testing.assert_array_equal(left, right)
        if kind == "digital":
            np.testing.assert_array_equal(
                np.ma.getmaskarray(left), np.ma.getmaskarray(right)
            )
    converted = selected.to_digital() if kind == "physical" else selected.to_physical()
    comparison = direct.to_digital() if kind == "physical" else direct.to_physical()
    np.testing.assert_array_equal(converted.signals.values, comparison.signals.values)
    selected_dir = tmp_path / "selected"
    direct_dir = tmp_path / "direct"
    selected_dir.mkdir()
    direct_dir.mkdir()
    selected.write(selected_dir / "copy")
    direct.write(direct_dir / "copy")
    for extension in ("hea", "dat"):
        assert (selected_dir / f"copy.{extension}").read_bytes() == (
            direct_dir / f"copy.{extension}"
        ).read_bytes()


def test_select_by_name_and_invalid_selection():
    """Names must identify one loaded channel; index and frame errors are clear."""
    read = wfdb.read_signals("sample-data/100", layout="uniform", stop=8)
    name = read.metadata.signals[1].name
    assert read.select(channel_names=[name]).metadata.n_signals == 1
    for kwargs, message in (
        ({"start": 3, "stop": 3}, "frame count"),
        ({"start": -1}, "frame count"),
        ({"stop": 9}, "frame count"),
        ({"channels": [0, 0]}, "distinct"),
        ({"channels": [2]}, "distinct"),
        ({"channels": []}, "nonempty"),
        ({"channel_names": ["missing"]}, "uniquely"),
        ({"channels": [0], "channel_names": [name]}, "either"),
    ):
        with pytest.raises(ValueError, match=message):
            read.select(**kwargs)


def test_raw_skew_selection_preserves_incomplete_tail_rule(tmp_path):
    """A trimmed raw view cannot silently write incomplete skewed data."""
    read = wfdb.read_signals(
        "sample-data/test01_00s_skew",
        layout="uniform",
        kind="digital",
        signal_alignment="raw",
    )
    selected = read.select(start=1, stop=10)
    destination = tmp_path / "short_raw"
    with pytest.raises(ValueError, match="lack extra tail samples"):
        selected.write(destination, signal_alignment="raw")
    assert not destination.with_suffix(".hea").exists()


@pytest.mark.parametrize("kind", ["physical", "digital"])
@pytest.mark.parametrize("layout", ["uniform", "expanded"])
def test_with_values_copies_and_keeps_metadata(kind, layout):
    """Replaced arrays have the same shape and independent storage."""
    read = wfdb.read_signals(
        "sample-data/mixedsignals", layout=layout, kind=kind, stop=5
    )
    arrays = read.signals.values if layout == "expanded" else (read.signals.values,)
    replacement = tuple(array.copy() for array in arrays)
    replacement[0][0] = 4
    input_values = replacement if layout == "expanded" else replacement[0]
    result = read.with_values(input_values)
    assert result.metadata.n_frames == read.metadata.n_frames
    assert result.source_header == read.source_header
    assert result.source_selection == read.source_selection
    assert result.metadata.channels[0].storage.init_value is None
    assert result.metadata.channels[0].storage.checksum is None
    copied = result.signals.values if layout == "expanded" else (result.signals.values,)
    for source, edited in zip(replacement, copied):
        np.testing.assert_array_equal(source, edited)
        assert not np.shares_memory(source, edited)


def test_with_values_requires_explicit_digital_missing_policy():
    """A stripped digital mask needs an explicit no-missing declaration."""
    read = wfdb.read_signals(
        "sample-data/100", layout="uniform", kind="digital", stop=5
    )
    bare = np.asarray(read.signals.values)
    with pytest.raises(ValueError, match='missing="none"'):
        read.with_values(bare)
    result = read.with_values(bare, missing="none")
    assert isinstance(result.signals.values, np.ma.MaskedArray)
    assert result.signals.values.mask is np.ma.nomask
    with pytest.raises(ValueError, match="already carry"):
        read.with_values(read.signals.values, missing="none")


def test_with_values_rejects_known_format_range_and_marker():
    """Digital replacements are checked against the loaded channel format."""
    read = wfdb.read_signals(
        "sample-data/100", layout="uniform", kind="digital", stop=5
    )
    values = read.signals.values.copy()
    values[0, 0] = -2048
    with pytest.raises(ValueError, match="missing marker"):
        read.with_values(values)
    values[0, 0] = 5000
    with pytest.raises(ValueError, match="valid range"):
        read.with_values(values)
    values[0, 0] = np.ma.masked
    assert read.with_values(values).signals.values.mask[0, 0]


def test_masked_digital_edit_preserves_gaps_and_copies_mask(tmp_path):
    """Selecting and replacing masked samples keeps masks independent."""
    source = tmp_path / "source"
    values = np.ma.array(
        [[1, 2], [99, 99], [3, 4], [5, 6]],
        mask=[[0, 0], [1, 1], [0, 0], [0, 0]],
        dtype="int16",
    )
    wfdb.write_signals(
        source,
        values,
        fs=125,
        kind="digital",
        formats=["16", "212"],
        channel_names=["I", "II"],
        units=["mV", "mV"],
        adc_gain=[200.0, 200.0],
        baseline=[0, 0],
    )
    read = wfdb.read_signals(source, kind="digital", layout="uniform")
    selected = read.select(start=1, stop=4, channels=[1, 0])
    np.testing.assert_array_equal(selected.signals.values.mask[0], [True, True])
    edited = selected.with_values(selected.signals.values)
    edited.signals.values[0, 0] = 7
    assert not edited.signals.values.mask[0, 0]
    assert selected.signals.values.mask[0, 0]
    edited.write(tmp_path / "edited")
    restored = wfdb.read_signals(tmp_path / "edited", kind="digital", layout="uniform")
    np.testing.assert_array_equal(
        restored.signals.values.mask, edited.signals.values.mask
    )


def test_with_values_rejects_wrong_kind_layout_and_shape():
    """Replacement validation happens at the edit call."""
    read = wfdb.read_signals("sample-data/100", layout="uniform", stop=5)
    for values, message in (
        (np.ones((5, 2), dtype="int16"), "wrong dtype"),
        (np.ones(5, dtype="float64"), "layout"),
        (np.ones((4, 2), dtype="float64"), "shape"),
        (np.ma.array(np.ones((5, 2))), "separate missing mask"),
        (np.full((5, 2), np.inf), "infinity"),
    ):
        with pytest.raises(ValueError, match=message):
            read.with_values(values)


def test_edited_digital_write_recomputes_header_features(tmp_path):
    """A changed value is written with its new initial value and checksum."""
    read = wfdb.read_signals(
        "sample-data/100", layout="uniform", kind="digital", stop=8
    )
    values = read.signals.values.copy()
    values[0, 0] += 10
    edited = read.with_values(values)
    destination = tmp_path / "edited"
    edited.write(destination)
    reread = wfdb.read_signals(destination, layout="uniform", kind="digital")
    np.testing.assert_array_equal(reread.signals.values, values)
    header = wfdb.read_header(destination)
    assert header.signals[0].init_value == int(values[0, 0])
    assert header.signals[0].checksum == int(np.sum(values[:, 0]) % 65536)


def test_edited_physical_write_keeps_calibration(tmp_path):
    """A physical selection is writable with its original calibration."""
    read = wfdb.read_signals("sample-data/100", layout="uniform", stop=8)
    selected = read.select(start=2, stop=6, channels=[1])
    destination = tmp_path / "selected"
    selected.write(destination)
    restored = wfdb.read_signals(destination, layout="uniform")
    assert restored.metadata.n_frames == 4
    assert restored.metadata.n_signals == 1
    assert (
        restored.metadata.signals[0].adc_gain == selected.metadata.signals[0].adc_gain
    )
    np.testing.assert_allclose(
        restored.signals.values, selected.signals.values, atol=1e-12
    )


@pytest.mark.parametrize("kind", ["physical", "digital"])
def test_converted_result_can_be_selected_and_replaced(kind):
    """Conversions retain the model needed for later validated edits."""
    read = wfdb.read_signals("sample-data/100", layout="uniform", kind=kind, stop=8)
    converted = read.to_digital() if kind == "physical" else read.to_physical()
    selected = converted.select(start=2, stop=5, channels=[1])
    assert selected.source_selection.start == 2
    assert selected.source_selection.channels == (1,)
    assert selected.signals.kind == converted.signals.kind
    edited = selected.with_values(selected.signals.values)
    np.testing.assert_array_equal(edited.signals.values, selected.signals.values)


@pytest.mark.parametrize(
    "name",
    [
        "digital_uniform",
        "digital_expanded",
        "digital_multi_segment",
        "physical_uniform",
        "physical_expanded",
    ],
)
def test_old_saved_read_can_use_new_edits(name):
    """A v5.17.0 pickle remains editable without fabricating source fields."""
    fixture = Path(f"tests/fixtures/signal_read_v5_17/{name}.pkl")
    read = pickle.loads(fixture.read_bytes())
    selected = read.select(start=1, stop=3, channels=[0])
    edited = selected.with_values(selected.signals.values)
    assert edited.metadata.n_frames == 2
    assert edited.metadata.n_signals == 1
    assert edited.source_header is None
    np.testing.assert_array_equal(edited.signals.values, selected.signals.values)
