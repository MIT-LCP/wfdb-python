"""Validated channel and comment edits on selected RecordData views."""

import pickle
from pathlib import Path

import numpy as np
import pytest

import wfdb


@pytest.mark.parametrize("kind", ["physical", "digital"])
@pytest.mark.parametrize("layout", ["uniform", "expanded"])
def test_channel_and_comment_edits_round_trip(tmp_path, kind, layout):
    """Edited text is written while values and source provenance are retained."""
    original = wfdb.read_signals("sample-data/100", kind=kind, layout=layout, stop=8)
    edited = original.with_channels(
        names=["ECG lead II", "ECG lead V5"], units=["uV", "uV"]
    ).with_comments(["Reviewed for release", "Units corrected"])
    assert [signal.name for signal in edited.metadata.signals] == [
        "ECG lead II",
        "ECG lead V5",
    ]
    assert [signal.units for signal in edited.metadata.signals] == ["uV", "uV"]
    assert edited.metadata.comments == ("Reviewed for release", "Units corrected")
    assert edited.source_header == original.source_header
    assert edited.source_selection == original.source_selection
    assert original.metadata.comments != edited.metadata.comments
    assert original.metadata.signals[0].name != edited.metadata.signals[0].name

    original_arrays = (
        original.signals.values if layout == "expanded" else (original.signals.values,)
    )
    edited_arrays = (
        edited.signals.values if layout == "expanded" else (edited.signals.values,)
    )
    for source, result in zip(original_arrays, edited_arrays):
        np.testing.assert_array_equal(result, source)
        assert not np.shares_memory(result, source)
        if kind == "digital":
            np.testing.assert_array_equal(
                np.ma.getmaskarray(result), np.ma.getmaskarray(source)
            )

    converted = edited.to_digital() if kind == "physical" else edited.to_physical()
    reference = original.to_digital() if kind == "physical" else original.to_physical()
    converted_arrays = (
        converted.signals.values
        if layout == "expanded"
        else (converted.signals.values,)
    )
    reference_arrays = (
        reference.signals.values
        if layout == "expanded"
        else (reference.signals.values,)
    )
    for actual, expected in zip(converted_arrays, reference_arrays):
        np.testing.assert_array_equal(actual, expected)
    assert converted.metadata.signals[0].name == "ECG lead II"
    assert converted.metadata.signals[0].units == "uV"

    edited.write(tmp_path / "edited")
    restored = wfdb.read_signals(tmp_path / "edited", kind=kind, layout=layout)
    assert [signal.name for signal in restored.metadata.signals] == [
        "ECG lead II",
        "ECG lead V5",
    ]
    assert [signal.units for signal in restored.metadata.signals] == ["uV", "uV"]
    assert restored.metadata.comments == edited.metadata.comments


def test_units_can_be_fixed_when_source_names_are_duplicate(tmp_path):
    """Only a supplied names sequence needs to pass uniqueness validation."""
    values = np.arange(16, dtype="<i2").reshape(8, 2)
    (tmp_path / "duplicate.dat").write_bytes(values.tobytes())
    (tmp_path / "duplicate.hea").write_text(
        "duplicate 2 125 8\n"
        "duplicate.dat 16 200/mV 16 0 0 0 0 same\n"
        "duplicate.dat 16 200/mV 16 0 0 0 0 same\n"
    )
    read = wfdb.read_signals(tmp_path / "duplicate", kind="digital", layout="uniform")
    corrected = read.with_channels(units=["uV", "mV"])
    assert [signal.name for signal in corrected.metadata.signals] == ["same", "same"]
    assert [signal.units for signal in corrected.metadata.signals] == ["uV", "mV"]
    renamed = corrected.with_channels(names=["ECG lead I", "ECG lead II"])
    assert [signal.name for signal in renamed.metadata.signals] == [
        "ECG lead I",
        "ECG lead II",
    ]


def test_invalid_metadata_edits_fail_when_called():
    """Bad header text is rejected before any write is attempted."""
    read = wfdb.read_signals("sample-data/100", layout="uniform", stop=4)
    for kwargs, message in (
        ({}, "Pass names or units"),
        ({"names": ["only one"]}, "one value per loaded channel"),
        ({"names": ["same", "same"]}, "unique"),
        ({"names": ["", "V5"]}, "nonempty"),
        ({"names": [" MLII", "V5"]}, "surrounding whitespace"),
        ({"names": ["MLII ", "V5"]}, "surrounding whitespace"),
        ({"names": ["MLII\nother", "V5"]}, "control characters"),
        ({"units": ["m V", "mV"]}, "no whitespace"),
        ({"units": ["", "mV"]}, "nonempty"),
    ):
        with pytest.raises(ValueError, match=message):
            read.with_channels(**kwargs)
    for comments in (["first\nsecond"], ["first\tsecond"]):
        with pytest.raises(ValueError, match="tabs or line breaks"):
            read.with_comments(comments)
    with pytest.raises(TypeError, match="sequence of strings"):
        read.with_comments("one comment")


@pytest.mark.parametrize(
    ("field", "text"),
    [
        ("names", "ECG lead II"),
        ("names", "a:b"),
        ("names", "#x"),
        ("names", "200/mV"),
        ("names", "A" * 300),
        ("units", "mV/s"),
        ("units", "uV(x)"),
        ("units", "%"),
        ("units", "a:b"),
        ("units", "m#V"),
        ("units", "("),
        ("units", "mV)"),
    ],
)
def test_printable_header_text_round_trips(tmp_path, field, text):
    """Accepted punctuation and internal spaces survive writing and reading."""
    read = wfdb.read_signals("sample-data/100", layout="uniform", stop=4)
    other = "V5" if field == "names" else "mV"
    edited = read.with_channels(**{field: [text, other]})
    edited.write(tmp_path / "edited")
    restored = wfdb.read_signals(tmp_path / "edited", layout="uniform")
    actual = (
        restored.metadata.signals[0].name
        if field == "names"
        else restored.metadata.signals[0].units
    )
    assert actual == text


def test_comment_with_internal_hash_round_trips(tmp_path):
    """An internal hash is preserved even though edge hashes are stripped."""
    read = wfdb.read_signals("sample-data/100", layout="uniform", stop=4)
    read.with_comments(["Reviewed #1"]).write(tmp_path / "edited")
    restored = wfdb.read_signals(tmp_path / "edited", layout="uniform")
    assert restored.metadata.comments == ("Reviewed #1",)


@pytest.mark.parametrize(
    ("method", "value", "message"),
    [
        ("names", "é ü", "printable ASCII"),
        ("names", "a\u00a0b", "printable ASCII"),
        ("units", "°C", "printable ASCII"),
        ("comments", "é unicode", "printable ASCII"),
        ("comments", "  leading space", "start or end"),
        ("comments", "#hash", "start or end"),
        ("comments", "trailing space ", "start or end"),
        ("comments", "trailing#", "start or end"),
    ],
)
def test_text_lost_by_reader_is_rejected(method, value, message):
    """Validation does not accept text that the current parser changes."""
    read = wfdb.read_signals("sample-data/100", layout="uniform", stop=4)
    with pytest.raises(ValueError, match=message):
        if method == "comments":
            read.with_comments([value])
        else:
            other = "V5" if method == "names" else "mV"
            read.with_channels(**{method: [value, other]})


def test_metadata_edits_keep_segment_provenance_and_prior_value_edits(tmp_path):
    """Metadata-only edits preserve segment mappings and edit state."""
    read = wfdb.read_signals(
        "sample-data/multi-segment/fixed1/v102s",
        kind="digital",
        layout="uniform",
        start=74996,
        stop=75004,
    )
    selected = read.select(start=2, stop=6)
    names = [f"ECG lead {index}" for index in range(selected.metadata.n_signals)]
    edited = selected.with_channels(names=names)
    assert edited.source_header == selected.source_header
    assert edited.source_segments == selected.source_segments
    assert edited.source_selection == selected.source_selection
    assert edited._edited_values
    assert edited.metadata.channels[0].storage.checksum == (
        selected.metadata.channels[0].storage.checksum
    )
    edited.write(tmp_path / "flattened")
    restored = wfdb.read_signals(
        tmp_path / "flattened", kind="digital", layout="uniform"
    )
    assert [signal.name for signal in restored.metadata.signals] == names


def test_old_pickle_can_edit_metadata_without_inventing_provenance():
    """Saved RecordData from 5.17.0 can use the new edit methods."""
    fixture = (
        Path(__file__).parent / "fixtures" / "signal_read_v5_17" / "digital_uniform.pkl"
    )
    read = pickle.loads(fixture.read_bytes())
    names = [f"Channel {index}" for index in range(read.metadata.n_signals)]
    edited = read.with_channels(names=names).with_comments(["Corrected"])
    assert edited._model is None
    assert edited.source_header is None
    assert edited.metadata.comments == ("Corrected",)
    assert [signal.name for signal in edited.metadata.signals] == names
    assert not np.shares_memory(read.signals.values, edited.signals.values)
