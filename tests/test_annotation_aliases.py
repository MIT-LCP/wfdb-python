"""Readable aliases for annotation fields."""

import copy
import pickle

import numpy as np
import pytest

import wfdb


def _annotation(**kwargs):
    return wfdb.Annotation(
        record_name="x",
        extension="atr",
        sample=np.array([10, 20]),
        symbol=["N", "V"],
        **kwargs,
    )


def test_channels_alias_shares_one_array():
    """Both spellings use the same mutable array and one stored field."""
    values = np.array([0, 1])
    annotation = _annotation(channels=values)
    assert annotation.channels is annotation.chan is values
    assert "channels" not in vars(annotation)

    annotation.channels[1] = 2
    assert annotation.chan.tolist() == [0, 2]
    replacement = np.array([1, 0])
    annotation.chan = replacement
    assert annotation.channels is replacement
    annotation.channels = None
    assert annotation.chan is None


def test_constructor_rejects_both_channel_spellings():
    """Two channel arrays cannot be supplied together."""
    with pytest.raises(TypeError, match="both chan and channels"):
        _annotation(chan=np.array([0, 0]), channels=np.array([1, 1]))


@pytest.mark.parametrize(
    ("value", "error"),
    [
        ([0, 1], TypeError),
        (np.array([[0, 1]]), TypeError),
        (np.array(["0", "1"]), TypeError),
        (np.array([True, False]), TypeError),
        (np.array([True, 0], dtype=object), TypeError),
        (np.array([0.5, 1.0]), ValueError),
        (np.array([np.nan, 1.0]), ValueError),
        (np.array([-1, 0]), ValueError),
        (np.array([0, 256]), ValueError),
    ],
)
def test_new_channel_name_rejects_invalid_values(value, error):
    """New assignments are checked without changing legacy chan writes."""
    with pytest.raises(error, match="channels"):
        _annotation(channels=value)

    annotation = _annotation(chan=np.array([0, 0]))
    with pytest.raises(error, match="channels"):
        annotation.channels = value
    assert annotation.chan.tolist() == [0, 0]
    annotation.chan = value
    assert annotation.channels is value


def test_channels_alias_survives_copy_and_pickle():
    """Saved and copied annotations retain one channel field."""
    original = _annotation(channels=np.array([0, 255]))
    for annotation in (
        copy.copy(original),
        copy.deepcopy(original),
        pickle.loads(pickle.dumps(original)),
    ):
        assert annotation.channels is annotation.chan
        assert annotation.channels.tolist() == [0, 255]
        assert "channels" not in vars(annotation)


def test_selected_read_and_write_use_channels_alias(tmp_path):
    """The alias reflects read selection and is used in written annotations."""
    source = wfdb.read_annotations("sample-data/100.atr", stop=1000)
    assert source.channels is source.chan
    assert source.channels.shape == source.sample.shape

    annotation = _annotation(channels=np.array([0, 255]))
    annotation.write(tmp_path / "x.atr")
    result = wfdb.read_annotations(tmp_path / "x.atr")
    assert result.channels.tolist() == [0, 255]
    assert annotation.channels.tolist() == [0, 255]


@pytest.mark.parametrize(
    ("legacy", "alias", "values"),
    [
        ("sample", "sample_indices", np.array([10, 20])),
        ("symbol", "symbols", ["N", "V"]),
        ("subtype", "subtypes", np.array([0, 1])),
        ("chan", "channels", np.array([0, 1])),
        ("num", "numbers", np.array([0, 1])),
        ("aux_note", "notes", [None, "note"]),
        ("label_store", "label_codes", np.array([1, 5])),
        ("description", "descriptions", ["Normal beat", "PVC"]),
    ],
)
def test_aliases_share_the_legacy_field(legacy, alias, values):
    annotation = _annotation()
    setattr(annotation, alias, values)
    assert getattr(annotation, legacy) is values
    assert getattr(annotation, alias) is values
    assert alias not in vars(annotation)

    replacement = None if legacy != "sample" else np.array([30, 40])
    setattr(annotation, legacy, replacement)
    assert getattr(annotation, alias) is replacement


def test_constructor_accepts_new_spellings_together():
    annotation = wfdb.Annotation(
        record_name="x",
        extension="atr",
        sample_indices=np.array([10, 20]),
        symbols=["N", "V"],
        subtypes=np.array([0, 1]),
        channels=np.array([0, 1]),
        numbers=np.array([0, 1]),
        notes=[None, "note"],
        label_codes=np.array([1, 5]),
        descriptions=["Normal beat", "PVC"],
    )
    assert annotation.n_annotations == annotation.ann_len == 2
    for legacy, alias in (
        ("sample", "sample_indices"),
        ("symbol", "symbols"),
        ("subtype", "subtypes"),
        ("chan", "channels"),
        ("num", "numbers"),
        ("aux_note", "notes"),
        ("label_store", "label_codes"),
        ("description", "descriptions"),
    ):
        assert getattr(annotation, legacy) is getattr(annotation, alias)

    annotation.sample_indices = np.array([10])
    assert annotation.n_annotations == annotation.ann_len == 1
    annotation.sample = np.array([10, 20, 30])
    assert annotation.n_annotations == 3
    assert annotation.ann_len == 1
    with pytest.raises(AttributeError):
        annotation.n_annotations = 99


@pytest.mark.parametrize(
    ("legacy", "alias", "values"),
    [
        ("sample", "sample_indices", np.array([1, 2])),
        ("symbol", "symbols", ["N", "V"]),
        ("subtype", "subtypes", np.array([0, 1])),
        ("chan", "channels", np.array([0, 1])),
        ("num", "numbers", np.array([0, 1])),
        ("aux_note", "notes", [None, "note"]),
        ("label_store", "label_codes", np.array([1, 5])),
        ("description", "descriptions", ["Normal beat", "PVC"]),
    ],
)
def test_constructor_rejects_both_spellings(legacy, alias, values):
    kwargs = {"record_name": "x", "extension": "atr", "sample": np.array([1, 2])}
    kwargs[legacy] = values
    kwargs[alias] = values
    with pytest.raises(TypeError, match=f"both {legacy} and {alias}"):
        wfdb.Annotation(**kwargs)


def test_constructor_requires_sample_positions():
    with pytest.raises(TypeError, match="sample or sample_indices"):
        wfdb.Annotation(record_name="x", extension="atr")


def test_n_annotations_tracks_positions_when_legacy_count_is_stale():
    annotation = wfdb.read_annotations("sample-data/100.atr", stop=2000)
    annotation.sample = annotation.sample[:3]
    assert annotation.n_annotations == 3
    annotation.ann_len = "stale"
    assert annotation.n_annotations == 3
    with pytest.raises(AttributeError):
        annotation.n_annotations = 99


@pytest.mark.parametrize(
    ("alias", "value", "error"),
    [
        ("sample_indices", None, TypeError),
        ("sample_indices", np.array([20, 10]), ValueError),
        ("sample_indices", np.array([True, 1], dtype=object), TypeError),
        ("symbols", ["N", "bad symbol"], ValueError),
        ("subtypes", np.array([0, 128]), ValueError),
        ("numbers", np.array([0, 128]), ValueError),
        ("notes", [None, "\u20ac"], ValueError),
        ("label_codes", np.array([0, 1]), ValueError),
        ("descriptions", ["Normal beat", 1], TypeError),
    ],
)
def test_invalid_new_assignment_preserves_old_value(alias, value, error):
    annotation = _annotation()
    legacy = {
        "sample_indices": "sample",
        "symbols": "symbol",
        "subtypes": "subtype",
        "numbers": "num",
        "notes": "aux_note",
        "label_codes": "label_store",
        "descriptions": "description",
    }[alias]
    previous = getattr(annotation, legacy)
    with pytest.raises(error, match=alias):
        setattr(annotation, alias, value)
    assert getattr(annotation, legacy) is previous


def test_read_copy_pickle_and_write_with_new_names(tmp_path):
    source = wfdb.read_annotations("sample-data/100.atr", stop=1000)
    for annotation in (
        source,
        copy.copy(source),
        copy.deepcopy(source),
        pickle.loads(pickle.dumps(source)),
    ):
        assert annotation.sample_indices is annotation.sample
        assert annotation.symbols is annotation.symbol
        assert annotation.subtypes is annotation.subtype
        assert annotation.channels is annotation.chan
        assert annotation.numbers is annotation.num
        assert annotation.notes is annotation.aux_note
        assert annotation.label_codes is annotation.label_store
        assert annotation.descriptions is annotation.description
        assert annotation.n_annotations == annotation.ann_len

    output = wfdb.Annotation(
        record_name="x",
        extension="atr",
        sample_indices=np.array([10, 20]),
        symbols=["N", "V"],
        subtypes=np.array([0, 1]),
        channels=np.array([0, 1]),
        numbers=np.array([0, 1]),
        notes=[None, "note"],
    )
    output.write(tmp_path / "x.atr")
    result = wfdb.read_annotations(tmp_path / "x.atr")
    assert result.sample_indices.tolist() == [10, 20]
    assert result.symbols == ["N", "V"]
    assert result.subtypes.tolist() == [0, 1]
    assert result.channels.tolist() == [0, 1]
    assert result.numbers.tolist() == [0, 1]
    assert result.notes == ["", "note"]


def test_new_label_aliases_preserve_missing_raw_labels(tmp_path):
    """Missing names from raw codes can be reassigned through new spellings."""
    annotation = wfdb.Annotation(
        record_name="x",
        extension="atr",
        sample_indices=np.array([10, 20]),
        label_codes=np.array([1, 5]),
        symbols=np.array([np.nan, "V"], dtype=object),
        descriptions=np.array(
            [np.nan, "Premature ventricular contraction"], dtype=object
        ),
    )
    symbols = annotation.symbols
    descriptions = annotation.descriptions
    annotation.symbols = symbols
    annotation.descriptions = descriptions
    assert annotation.symbols is symbols
    assert annotation.descriptions is descriptions
    annotation.write(tmp_path / "x.atr")
    result = wfdb.read_annotations(tmp_path / "x.atr", label_fields="label_store")
    assert result.label_codes.tolist() == [1, 5]
