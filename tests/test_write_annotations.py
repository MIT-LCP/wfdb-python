"""Tests for writing an Annotation to an explicit filename."""

import pathlib
import warnings
from fractions import Fraction

import fsspec
import numpy as np
import pandas as pd
import pytest

import wfdb


def test_local_round_trip_preserves_source(tmp_path):
    """The new writer uses the filename and leaves the source object alone."""
    source = wfdb.read_annotations("sample-data/100.atr", stop=3600)
    assert source.label_store is None
    path = tmp_path / "copy.atr"

    assert wfdb.write_annotations(path, source) is None

    result = wfdb.read_annotations(path)
    np.testing.assert_array_equal(result.sample, source.sample)
    assert result.symbol == source.symbol
    assert result.fs == source.fs
    assert result.record_name == "copy"
    assert source.record_name == "100"
    assert source.extension == "atr"
    assert source.label_store is None


def test_annotation_write_method_accepts_filename_and_write_fs(tmp_path):
    """The method writes to a new name without changing the source object."""
    source = wfdb.read_annotations("sample-data/100.atr", stop=3600)
    path = tmp_path / "copy.atr"

    assert source.write(path, write_fs=False) is None

    result = wfdb.read_annotations(path)
    np.testing.assert_array_equal(result.sample, source.sample)
    assert result.fs is None
    assert source.fs is not None
    assert source.record_name == "100"
    assert source.extension == "atr"


def test_custom_labels_are_not_changed(tmp_path):
    """Writing from symbols does not replace the caller's custom labels."""
    source = wfdb.Annotation(
        record_name="source",
        extension="atr",
        sample=np.array([10, 20]),
        symbol=["X", "X"],
        custom_labels=[(42, "X", "Custom event")],
        fs=250,
    )
    wfdb.write_annotations(tmp_path / "copy.atr", source)
    result = wfdb.read_annotations(tmp_path / "copy.atr", label_fields="label_store")
    np.testing.assert_array_equal(result.label_store, [42, 42])
    assert source.custom_labels == [(42, "X", "Custom event")]
    assert source.symbol == ["X", "X"]
    assert source.label_store is None


def test_write_fs_can_be_omitted(tmp_path):
    """The optional flag controls whether fs is stored in the file."""
    source = wfdb.read_annotations("sample-data/100.atr", stop=3600)
    path = tmp_path / "without_fs.atr"
    wfdb.write_annotations(path, source, write_fs=False)
    assert wfdb.read_annotations(path).fs is None


def test_empty_annotation_without_labels_can_be_written(tmp_path):
    """An empty annotation file needs no event label field."""
    source = wfdb.Annotation("source", "atr", np.array([], dtype=np.int64))
    output = tmp_path / "empty.atr"
    wfdb.write_annotations(output, source)

    assert output.read_bytes() == b"\x00\x00"
    reread = wfdb.read_annotations(output)
    assert reread.sample.size == 0
    assert reread.fs is None
    assert source.record_name == "source"


def test_empty_annotation_preserves_custom_labels(tmp_path):
    """An empty file can still carry sampling rate and label definitions."""
    source = wfdb.Annotation(
        "source",
        "atr",
        np.array([], dtype=np.int64),
        custom_labels=[(42, "X", "Custom event")],
        fs=250,
    )
    output = tmp_path / "empty.atr"
    source.write(output)
    reread = wfdb.read_annotations(output)

    assert reread.sample.size == 0
    assert reread.fs == 250
    assert reread.custom_labels.loc[42, "symbol"] == "X"
    assert source.custom_labels == [(42, "X", "Custom event")]


def test_empty_annotation_rejects_nonempty_event_fields(tmp_path):
    """The empty-file path does not discard inconsistent event data."""
    source = wfdb.Annotation(
        "source", "atr", np.array([], dtype=np.int64), symbol=["N"]
    )
    with pytest.raises(ValueError, match="lengths of the 'sample' and 'symbol'"):
        source.write(tmp_path / "empty.atr")


def test_digit_prefixed_annotator_round_trip(tmp_path):
    """The writer accepts digit-prefixed annotators already accepted by reads."""
    source = wfdb.read_annotations("sample-data/100.atr", stop=3600)
    path = tmp_path / "copy.16a"
    wfdb.write_annotations(path, source)
    result = wfdb.read_annotations(path)
    np.testing.assert_array_equal(result.sample, source.sample)
    assert result.extension == "16a"


@pytest.mark.parametrize("label_fields", ["symbol", "description", "label_store"])
def test_unknown_label_code_round_trip(tmp_path, label_fields, undefined_wabp):
    """Unknown numeric codes survive a read and write in every label mode."""
    source = wfdb.read_annotations(undefined_wabp, label_fields=label_fields)
    assert np.count_nonzero(source.label_store == 42) == 45
    if label_fields != "label_store":
        assert any(pd.isna(value) for value in getattr(source, label_fields))

    output = tmp_path / "copy.wabp"
    wfdb.write_annotations(output, source)
    result = wfdb.read_annotations(output, label_fields="label_store")
    np.testing.assert_array_equal(result.sample, source.sample)
    np.testing.assert_array_equal(result.label_store, source.label_store)
    assert result.aux_note == source.aux_note


def test_legacy_writer_round_trips_unknown_code(tmp_path, undefined_wabp):
    """An Annotation read with an unknown code can use its legacy writer."""
    source = wfdb.rdann(str(undefined_wabp.with_suffix("")), "wabp")
    assert source.label_store is not None
    source.wrann(write_fs=True, write_dir=tmp_path)
    result = wfdb.rdann(
        str(tmp_path / "12726"), "wabp", return_label_elements=["label_store"]
    )
    np.testing.assert_array_equal(result.label_store, source.label_store)


@pytest.mark.parametrize("writer", ["new", "legacy"])
def test_known_symbol_edit_survives_other_unknown_codes(
    tmp_path, writer, undefined_wabp
):
    """An unknown label elsewhere must not discard an edited known symbol."""
    source = wfdb.rdann(str(undefined_wabp.with_suffix("")), "wabp")
    assert source.symbol[4] == "N"
    source.symbol[4] = "V"
    output = tmp_path / "edit.wabp"
    if writer == "new":
        wfdb.write_annotations(output, source)
    else:
        source.record_name = "edit"
        source.wrann(write_dir=tmp_path)

    result = wfdb.read_annotations(output, label_fields=["symbol", "label_store"])
    assert result.symbol[4] == "V"
    assert result.label_store[4] != source.label_store[4]
    assert np.count_nonzero(result.label_store == 42) == 45


def test_known_description_edit_survives_other_unknown_codes(tmp_path, undefined_wabp):
    """A known description edit also takes precedence over its stored code."""
    source = wfdb.read_annotations(undefined_wabp, label_fields="description")
    source.description[4] = "Premature ventricular contraction"
    output = tmp_path / "edit.wabp"
    wfdb.write_annotations(output, source)
    result = wfdb.read_annotations(output, label_fields="label_store")
    assert result.label_store[4] == 5
    assert np.count_nonzero(result.label_store == 42) == 45


def test_replacing_all_unknown_symbols_updates_their_codes(tmp_path, undefined_wabp):
    """Explicitly replacing unknown symbols changes their stored codes."""
    source = wfdb.read_annotations(undefined_wabp)
    source.symbol = ["V" if pd.isna(value) else value for value in source.symbol]
    output = tmp_path / "replaced.wabp"
    wfdb.write_annotations(output, source)
    result = wfdb.read_annotations(output, label_fields="label_store")
    assert np.count_nonzero(result.label_store == 42) == 0
    assert np.count_nonzero(result.label_store == 5) >= 45


def test_unknown_code_appears_in_label_summary(undefined_wabp):
    """A summary counts codes without a standard label name."""
    result = wfdb.read_annotations(undefined_wabp, summarize_labels=True)
    assert result.contained_labels.loc[42, "n_occurrences"] == 45
    assert pd.isna(result.contained_labels.loc[42, "symbol"])


def test_legacy_instance_writer_accepts_digit_prefixed_annotator(tmp_path):
    """The extension fix applies to the existing instance writer too."""
    source = wfdb.read_annotations("sample-data/100.atr", stop=3600)
    source.record_name = "copy"
    source.extension = "16a"
    source.wrann(write_fs=True, write_dir=tmp_path)
    assert (tmp_path / "copy.16a").exists()


@pytest.mark.parametrize(
    "path", ["memory://write-annotations/copy.atr", "memory://copy.atr"]
)
def test_memory_uri_round_trip(path):
    """A complete cloud filename writes through the existing staged writer."""
    source = wfdb.read_annotations("sample-data/100.atr", stop=3600)
    memory = fsspec.filesystem("memory")
    try:
        wfdb.write_annotations(path, source)
        result = wfdb.read_annotations(path)
        np.testing.assert_array_equal(result.sample, source.sample)
        assert result.fs == source.fs
    finally:
        if memory.exists(path):
            memory.rm(path)


@pytest.mark.parametrize("path", ["copy", "copy.hea", "copy.dat"])
def test_invalid_annotation_filename_is_rejected(path, tmp_path):
    """An output path must name an annotation file."""
    source = wfdb.read_annotations("sample-data/100.atr", stop=3600)
    with pytest.raises(ValueError):
        wfdb.write_annotations(tmp_path / path, source)
    assert not (tmp_path / path).exists()


def test_archives_and_physionet_destinations_are_rejected(tmp_path):
    """Unsupported destinations fail before writing any file."""
    source = wfdb.read_annotations("sample-data/100.atr", stop=3600)
    with pytest.raises(ValueError, match="write them with the record"):
        wfdb.write_annotations(tmp_path / "copy.wfdb", source)
    with pytest.raises(ValueError, match="physionet://"):
        wfdb.write_annotations("physionet://mitdb/1.0.0/copy.atr", source)


def test_annotation_object_is_required(tmp_path):
    """The writer does not accept an unrelated data object."""
    with pytest.raises(TypeError, match="annotation must be an Annotation"):
        wfdb.write_annotations(pathlib.Path(tmp_path / "copy.atr"), object())


def _write_with_method(path, annotation):
    annotation.write(path)


WRITERS = pytest.mark.parametrize(
    "write",
    [wfdb.write_annotations, _write_with_method],
    ids=["write_annotations", "Annotation.write"],
)


@WRITERS
def test_annotation_without_label_field_has_clear_error(write, tmp_path):
    """A non-empty annotation needs a label field, with a plain message."""
    source = wfdb.Annotation("x", "atr", np.array([1]))
    with pytest.raises(ValueError) as error:
        write(tmp_path / "x.atr", source)
    assert str(error.value) == (
        "A non-empty annotation needs at least one label field: "
        "label_store, symbol, or description"
    )
    assert not (tmp_path / "x.atr").exists()


@WRITERS
@pytest.mark.parametrize(
    ("sample", "message"),
    [
        ([], "The sample field must be a one-dimensional NumPy array"),
        (np.array([[1]]), "The sample field must be a one-dimensional NumPy array"),
        (np.array(["1"]), "The sample field must contain integers"),
    ],
    ids=["list", "two-dimensional", "strings"],
)
def test_invalid_sample_has_clear_error(write, sample, message, tmp_path):
    """An invalid sample field gives a plain message before writing."""
    symbol = ["N"] * len(np.ravel(sample))
    source = wfdb.Annotation("x", "atr", sample, symbol=symbol)
    with pytest.raises(TypeError) as error:
        write(tmp_path / "x.atr", source)
    assert str(error.value) == message
    assert not (tmp_path / "x.atr").exists()


@WRITERS
@pytest.mark.parametrize(
    ("fields", "message"),
    [
        ({"chan": [0]}, "The chan field must be a one-dimensional NumPy array"),
        ({"symbol": "N"}, "The symbol field must be a list or NumPy array of strings"),
        ({"fs": "360"}, "The fs field must be a number"),
    ],
    ids=["chan", "symbol", "fs"],
)
def test_invalid_field_types_have_plain_messages(write, fields, message, tmp_path):
    """Type errors name the field and what it should be, as plain text."""
    source = wfdb.Annotation("x", "atr", np.array([1]), **({"symbol": ["N"]} | fields))
    with pytest.raises(TypeError) as error:
        write(tmp_path / "x.atr", source)
    assert str(error.value) == message


def test_whole_number_float_samples_are_still_written(tmp_path):
    """The array check keeps accepting whole-number floating sample values."""
    source = wfdb.Annotation("x", "atr", np.array([1.0, 5.0]), symbol=["N", "V"])
    wfdb.write_annotations(tmp_path / "x.atr", source)
    np.testing.assert_array_equal(
        wfdb.read_annotations(tmp_path / "x.atr").sample, [1, 5]
    )


NUMERIC_FIELDS = ["sample", "label_store", "subtype", "chan", "num"]


def _with_numeric_field(field, values):
    """A one-event annotation with the given values in a numeric field."""
    fields = {"sample": np.array([1]), "symbol": ["N"]}
    if field == "label_store":
        fields.pop("symbol")
    fields[field] = values
    return wfdb.Annotation("x", "atr", **fields)


@WRITERS
@pytest.mark.parametrize("field", NUMERIC_FIELDS)
@pytest.mark.parametrize(
    "values",
    [
        np.array([1.5]),
        np.array([np.nan]),
        np.array([np.inf]),
        np.array([Fraction(3, 2)], dtype=object),
        np.array(["a"], dtype=object),
        np.array(["1"], dtype=object),
    ],
    ids=["fraction", "nan", "inf", "object-fraction", "object-text", "object-digit"],
)
def test_numeric_fields_must_be_whole_numbers(write, field, values, tmp_path):
    """Values that would be truncated or misread when encoded are rejected."""
    source = _with_numeric_field(field, values)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(ValueError) as error:
            write(tmp_path / "x.atr", source)
    assert str(error.value) == f"The '{field}' field must only contain whole numbers"
    assert not (tmp_path / "x.atr").exists()


@pytest.mark.parametrize("field", NUMERIC_FIELDS)
@pytest.mark.parametrize(
    "values",
    [np.array([1.0]), np.array([np.float32(1)], dtype=object)],
    ids=["float", "object"],
)
def test_whole_number_numeric_fields_are_written(field, values, tmp_path):
    """Whole-number floats and numeric object arrays are still accepted."""
    wfdb.write_annotations(tmp_path / "x.atr", _with_numeric_field(field, values))
    reread = wfdb.read_annotations(
        tmp_path / "x.atr", label_fields=["label_store", "symbol"]
    )
    assert getattr(reread, field).tolist() == [1]


@WRITERS
@pytest.mark.parametrize(
    "sample",
    [
        np.array([2**63], dtype=np.uint64),
        np.array([1e20]),
        np.array([2.0**53]),
        np.array([2**70], dtype=object),
    ],
    ids=["uint64", "float-1e20", "float-2**53", "object-int"],
)
def test_sample_numbers_must_be_below_2_53(write, sample, tmp_path):
    """Huge samples fail clearly instead of wrapping around or stalling."""
    source = wfdb.Annotation("x", "atr", sample, symbol=["N"])
    with pytest.raises(ValueError) as error:
        write(tmp_path / "x.atr", source)
    assert str(error.value) == "The 'sample' field must only contain values below 2**53"
    assert not (tmp_path / "x.atr").exists()


def test_decreasing_unsigned_samples_are_rejected(tmp_path):
    """Differences of unsigned samples cannot wrap around to pass the check."""
    source = wfdb.Annotation(
        "x", "atr", np.array([5, 3], dtype=np.uint64), symbol=["N", "N"]
    )
    with pytest.raises(ValueError, match="monotonically increasing"):
        wfdb.write_annotations(tmp_path / "x.atr", source)


def test_large_sample_gaps_round_trip(tmp_path):
    """Gaps around the SKIP boundaries are written and read back exactly."""
    skip = 2**31 - 1
    gaps = [1023, 1024, skip, skip + 1, skip + 1023, skip + 1024, 2 * skip, 2**40]
    sample = np.cumsum(gaps)
    source = wfdb.Annotation("x", "atr", sample, symbol=["N"] * len(sample))
    wfdb.write_annotations(tmp_path / "x.atr", source)
    np.testing.assert_array_equal(
        wfdb.read_annotations(tmp_path / "x.atr").sample, sample
    )


def test_signed_annotation_bytes(tmp_path):
    """Signed fields use one byte even alongside a SKIP and a padded note."""
    source = wfdb.Annotation(
        "x",
        "atr",
        sample_indices=np.array([1024, 1025]),
        symbols=["N", "N"],
        numbers=np.array([-128, -128]),
        subtypes=np.array([-1, 127]),
        channels=np.array([255, 255]),
        notes=["é", ""],
    )
    path = tmp_path / "x.atr"
    wfdb.write_annotations(path, source, write_fs=False)

    assert path.read_bytes() == bytes.fromhex(
        "00 ec 00 00 00 04 00 04 "  # SKIP 1024, then N
        "80 f0 ff f4 ff f8 "  # NUM -128, SUB -1, CHN 255
        "01 fc e9 00 "  # AUX with one Latin-1 byte and padding
        "01 04 7f f4 "  # N and SUB 127, carrying NUM and CHN forward
        "00 00"
    )
