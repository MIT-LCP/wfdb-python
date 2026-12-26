import functools
import os
import pathlib
import re
from decimal import Decimal
from fractions import Fraction

import numpy as np
import pandas as pd
import pytest

import wfdb


def test_legacy_annotation_table_names_print_the_same_tables(capsys):
    """The legacy names print the same tables, with a deprecation warning."""
    for old, new in (
        (wfdb.show_ann_labels, wfdb.show_annotation_labels),
        (wfdb.show_ann_classes, wfdb.show_annotation_classes),
    ):
        new()
        expected = capsys.readouterr().out
        with pytest.warns(DeprecationWarning, match="is deprecated"):
            old()
        assert capsys.readouterr().out == expected


class TestAnnotation:
    """Testing read and write of WFDB annotations, including Physionet streaming.

    Target files created using the original WFDB Software Package
    version 10.5.24
    """

    def test_1(self, source, temp_path):
        """Read a standard annotation file.

        Target file created with:
            rdann -r sample-data/100 -a atr > ann-1
        """
        annotation = wfdb.rdann("sample-data/100", "atr")

        # This is not the fault of the script. The annotation file specifies a
        # length 3
        annotation.aux_note[0] = "(N"
        # aux_note field with a null written after '(N' which the script correctly picks
        # up. I am just getting rid of the null in this unit test to compare with the
        # regexp output below which has no null to detect in the output text file of
        # rdann.

        # Target data from WFDB software package
        with open("tests/target-output/ann-1") as f:
            lines = tuple(f)
        nannot = len(lines)

        target_time = [None] * nannot
        target_sample = np.empty(nannot, dtype="object")
        target_symbol = [None] * nannot
        target_subtype = np.empty(nannot, dtype="object")
        target_chan = np.empty(nannot, dtype="object")
        target_num = np.empty(nannot, dtype="object")
        target_aux_note = [None] * nannot

        RXannot = re.compile(
            r"[ \t]*(?P<time>[\[\]\w\.:]+) +(?P<sample>\d+) +(?P<symbol>.) +(?P<subtype>\d+) +(?P<chan>\d+) +(?P<num>\d+)\t?(?P<aux_note>.*)"
        )

        for i in range(0, nannot):
            (
                target_time[i],
                target_sample[i],
                target_symbol[i],
                target_subtype[i],
                target_chan[i],
                target_num[i],
                target_aux_note[i],
            ) = RXannot.findall(lines[i])[0]

        # Convert objects into integers
        target_sample = target_sample.astype("int")
        target_num = target_num.astype("int")
        target_subtype = target_subtype.astype("int")
        target_chan = target_chan.astype("int")

        # Compare
        comp = [
            np.array_equal(annotation.sample, target_sample),
            np.array_equal(annotation.symbol, target_symbol),
            np.array_equal(annotation.subtype, target_subtype),
            np.array_equal(annotation.chan, target_chan),
            np.array_equal(annotation.num, target_num),
            annotation.aux_note == target_aux_note,
        ]

        # Test file streaming
        if source == "physionet":
            pn_annotation = wfdb.rdann(
                "100",
                "atr",
                pn_dir="mitdb",
                return_label_elements=["label_store", "symbol"],
            )
            pn_annotation.aux_note[0] = "(N"
            pn_annotation.create_label_map()

        # Test file writing
        annotation.wrann(write_fs=True, write_dir=temp_path)
        write_annotation = wfdb.rdann(
            os.path.join(temp_path, "100"),
            "atr",
            return_label_elements=["label_store", "symbol"],
        )
        write_annotation.create_label_map()

        assert comp == [True] * 6
        if source == "physionet":
            assert annotation.__eq__(pn_annotation)
        assert annotation.__eq__(write_annotation)

    def test_2(self, source, temp_path):
        """Annotation file with many aux_note strings.

        Target file created with:
            rdann -r sample-data/100 -a atr > ann-2
        """
        annotation = wfdb.rdann("sample-data/12726", "anI")

        # Target data from WFDB software package
        with open("tests/target-output/ann-2") as f:
            lines = tuple(f)
        nannot = len(lines)

        target_time = [None] * nannot
        target_sample = np.empty(nannot, dtype="object")
        target_symbol = [None] * nannot
        target_subtype = np.empty(nannot, dtype="object")
        target_chan = np.empty(nannot, dtype="object")
        target_num = np.empty(nannot, dtype="object")
        target_aux_note = [None] * nannot

        RXannot = re.compile(
            r"[ \t]*(?P<time>[\[\]\w\.:]+) +(?P<sample>\d+) +(?P<symbol>.) +(?P<subtype>\d+) +(?P<chan>\d+) +(?P<num>\d+)\t?(?P<aux_note>.*)"
        )

        for i in range(0, nannot):
            (
                target_time[i],
                target_sample[i],
                target_symbol[i],
                target_subtype[i],
                target_chan[i],
                target_num[i],
                target_aux_note[i],
            ) = RXannot.findall(lines[i])[0]

        # Convert objects into integers
        target_sample = target_sample.astype("int")
        target_num = target_num.astype("int")
        target_subtype = target_subtype.astype("int")
        target_chan = target_chan.astype("int")

        # Compare
        comp = [
            np.array_equal(annotation.sample, target_sample),
            np.array_equal(annotation.symbol, target_symbol),
            np.array_equal(annotation.subtype, target_subtype),
            np.array_equal(annotation.chan, target_chan),
            np.array_equal(annotation.num, target_num),
            annotation.aux_note == target_aux_note,
        ]
        # Test file streaming
        if source == "physionet":
            pn_annotation = wfdb.rdann(
                "12726",
                "anI",
                pn_dir="prcp",
                return_label_elements=["label_store", "symbol"],
            )
            pn_annotation.create_label_map()

        # Test file writing
        annotation.wrann(write_fs=True, write_dir=temp_path)
        write_annotation = wfdb.rdann(
            os.path.join(temp_path, "12726"),
            "anI",
            return_label_elements=["label_store", "symbol"],
        )
        write_annotation.create_label_map()

        assert comp == [True] * 6
        if source == "physionet":
            assert annotation.__eq__(pn_annotation)
        assert annotation.__eq__(write_annotation)

    def test_3(self, source, temp_path):
        """Annotation file with custom annotation types

        Target file created with:
            rdann -r sample-data/1003 -a atr > ann-3
        """
        annotation = wfdb.rdann("sample-data/1003", "atr")

        # Target data from WFDB software package
        with open("tests/target-output/ann-3") as f:
            lines = tuple(f)
        nannot = len(lines)

        target_time = [None] * nannot
        target_sample = np.empty(nannot, dtype="object")
        target_symbol = [None] * nannot
        target_subtype = np.empty(nannot, dtype="object")
        target_chan = np.empty(nannot, dtype="object")
        target_num = np.empty(nannot, dtype="object")
        target_aux_note = [None] * nannot

        RXannot = re.compile(
            r"[ \t]*(?P<time>[\[\]\w\.:]+) +(?P<sample>\d+) +(?P<symbol>.) +(?P<subtype>\d+) +(?P<chan>\d+) +(?P<num>\d+)\t?(?P<aux_note>.*)"
        )

        for i in range(0, nannot):
            (
                target_time[i],
                target_sample[i],
                target_symbol[i],
                target_subtype[i],
                target_chan[i],
                target_num[i],
                target_aux_note[i],
            ) = RXannot.findall(lines[i])[0]

        # Convert objects into integers
        target_sample = target_sample.astype("int")
        target_num = target_num.astype("int")
        target_subtype = target_subtype.astype("int")
        target_chan = target_chan.astype("int")

        # Compare
        comp = [
            np.array_equal(annotation.sample, target_sample),
            np.array_equal(annotation.symbol, target_symbol),
            np.array_equal(annotation.subtype, target_subtype),
            np.array_equal(annotation.chan, target_chan),
            np.array_equal(annotation.num, target_num),
            annotation.aux_note == target_aux_note,
        ]

        # Test file streaming
        if source == "physionet":
            pn_annotation = wfdb.rdann(
                "1003",
                "atr",
                pn_dir="challenge-2014/set-p2",
                return_label_elements=["label_store", "symbol"],
            )
            pn_annotation.create_label_map()

        # Test file writing
        annotation.wrann(write_fs=True, write_dir=temp_path)
        write_annotation = wfdb.rdann(
            os.path.join(temp_path, "1003"),
            "atr",
            return_label_elements=["label_store", "symbol"],
        )
        write_annotation.create_label_map()

        assert comp == [True] * 6
        if source == "physionet":
            assert annotation.__eq__(pn_annotation)
        assert annotation.__eq__(write_annotation)

    def test_4(self, temp_path):
        """Read and write annotations with large time skips

        Annotation file created by:
            echo "xxxxxxxxx 10000000000 N 0 0 0" | wrann -r huge -a qrs
        """
        annotation = wfdb.rdann("sample-data/huge", "qrs")
        assert annotation.sample[0] == 10000000000
        annotation.wrann(write_dir=temp_path)

        annotation1 = wfdb.rdann("sample-data/huge", "qrs")
        annotation2 = wfdb.rdann(os.path.join(temp_path, "huge"), "qrs")
        assert annotation1 == annotation2

    def test_5(self, temp_path):
        """Write and read annotations with custom labels."""
        ann_idx = np.array([1, 1000, 2000, 3000])
        ann_chan = np.array([3, 1, 2, 3])
        # write custom labels
        ann_label_store = np.array([4, 2, 1, 3])
        ann_custom_labels = {
            "label_store": [1, 2, 3, 4],
            "symbol": ["v", "l", "r", "z"],
            "description": ["pvc", "lbbb", "rbbb", "pac"],
        }
        ann_custom_labels = pd.DataFrame(data=ann_custom_labels)
        wfdb.wrann(
            "CustomLabel",
            "atr",
            ann_idx,
            chan=ann_chan,
            custom_labels=ann_custom_labels,
            label_store=ann_label_store,
            write_dir=temp_path,
        )
        ann = wfdb.rdann(os.path.join(temp_path, "CustomLabel"), "atr")
        assert ann.symbol == ["z", "l", "v", "r"]


def test_aux_note_round_trip(temp_path):
    """Latin-1 aux notes up to 255 characters are read back unchanged."""
    aux_note = ["x" * 255, "37°C, Müller", "(AFIB"]
    wfdb.wrann(
        "aux",
        "atr",
        np.array([1, 2, 3]),
        symbol=["+", "N", "+"],
        aux_note=aux_note,
        write_dir=temp_path,
    )
    ann = wfdb.rdann(os.path.join(temp_path, "aux"), "atr")
    assert ann.sample.tolist() == [1, 2, 3]
    assert ann.aux_note == aux_note


@pytest.mark.parametrize(
    "aux_note, match",
    [("x" * 256, "at most 255 characters"), ("(€)", "Latin-1")],
)
def test_aux_note_rejected(temp_path, aux_note, match):
    """Aux notes that can't be stored raise an error instead of being corrupted."""
    with pytest.raises(ValueError, match=match):
        wfdb.wrann(
            "bad_aux",
            "atr",
            np.array([1, 2]),
            symbol=["+", "N"],
            aux_note=[aux_note, ""],
            write_dir=temp_path,
        )
    assert not os.path.exists(os.path.join(temp_path, "bad_aux.atr"))


def test_aux_note_none(temp_path):
    """None in aux_note means no note, as for an empty string."""
    for name, aux_note in [("none", [None, "(VT", None]), ("empty", ["", "(VT", ""])]:
        wfdb.wrann(
            name,
            "atr",
            np.array([1, 5, 9]),
            symbol=["N", "N", "V"],
            aux_note=aux_note,
            write_dir=temp_path,
        )
    ann = wfdb.rdann(os.path.join(temp_path, "none"), "atr")
    assert ann.aux_note == ["", "(VT", ""]
    with (
        open(os.path.join(temp_path, "none.atr"), "rb") as f1,
        open(os.path.join(temp_path, "empty.atr"), "rb") as f2,
    ):
        assert f1.read() == f2.read()


def test_contained_labels_from_symbols():
    """Contained labels can be found from symbols alone"""
    ann = wfdb.rdann("sample-data/100", "atr")
    assert ann.label_store is None
    labels = ann.get_contained_labels(inplace=False)
    assert list(labels.columns) == [
        "label_store",
        "symbol",
        "description",
        "n_occurrences",
    ]
    assert labels.loc[1, "symbol"] == "N"
    assert labels["n_occurrences"].sum() == len(ann.sample)


def test_wrann_float_samples(temp_path):
    """Sample numbers stored as whole-number floats are written as integers"""
    sample = np.array([100, 2500, 70000])
    symbol = ["N", "V", "N"]
    wfdb.wrann("int", "atr", sample, symbol=symbol, fs=360, write_dir=temp_path)

    float_sample = sample.astype("float64")
    wfdb.wrann("float", "atr", float_sample, symbol=symbol, fs=360, write_dir=temp_path)
    assert float_sample.dtype == np.float64

    with (
        open(os.path.join(temp_path, "int.atr"), "rb") as f1,
        open(os.path.join(temp_path, "float.atr"), "rb") as f2,
    ):
        assert f1.read() == f2.read()


@pytest.mark.parametrize("sample", [[10.0, 20.5], [10.0, np.nan], [10.0, np.inf]])
def test_wrann_non_whole_samples(temp_path, sample):
    with pytest.raises(ValueError, match="whole numbers"):
        wfdb.wrann("x", "atr", np.array(sample), symbol=["N", "N"], write_dir=temp_path)


@pytest.mark.parametrize(
    "sample", [[10, 20], [10.0, 20.0], [np.float32(10), Fraction(20)]]
)
def test_wrann_object_samples(temp_path, sample):
    """Whole numbers in an object array are written as integers"""
    wfdb.wrann(
        "x",
        "atr",
        np.array(sample, dtype=object),
        symbol=["N", "N"],
        write_dir=temp_path,
    )
    ann = wfdb.rdann(os.path.join(temp_path, "x"), "atr")
    assert ann.sample.tolist() == [10, 20]


@pytest.mark.parametrize(
    "sample",
    [[10.0, 20.5], [10, Fraction(41, 2)], [10, Decimal("20.5")], [10.0, np.nan]],
)
def test_wrann_non_whole_object_samples(temp_path, sample):
    with pytest.raises(ValueError, match="whole numbers"):
        wfdb.wrann(
            "x",
            "atr",
            np.array(sample, dtype=object),
            symbol=["N", "N"],
            write_dir=temp_path,
        )


def test_rdann_path():
    """rdann accepts a pathlib.Path as the record name"""
    expected = wfdb.rdann("sample-data/100", "atr")
    annotation = wfdb.rdann(pathlib.Path("sample-data/100"), "atr")
    assert annotation.record_name == "100"
    np.testing.assert_array_equal(annotation.sample, expected.sample)
    assert annotation.symbol == expected.symbol


def test_subtype_chan_num_round_trip(temp_path):
    """Subtype (signed), chan and num values are read back unchanged."""
    subtype = np.array([-128, -1, 0, 127])
    chan = np.array([0, 255, 255, 3])
    num = np.array([5, 5, 100, 127])
    wfdb.wrann(
        "fields",
        "atr",
        np.array([10, 20, 30, 40]),
        symbol=["N", "V", "N", "A"],
        subtype=subtype,
        chan=chan,
        num=num,
        write_dir=temp_path,
    )
    ann = wfdb.rdann(os.path.join(temp_path, "fields"), "atr")
    assert ann.subtype.tolist() == subtype.tolist()
    assert ann.chan.tolist() == chan.tolist()
    assert ann.num.tolist() == num.tolist()


def test_rdann_fs_without_header(tmp_path):
    """fs is None if the annotation file has no fs and there is no header."""
    wfdb.wrann(
        "nohea", "atr", np.array([10, 20]), symbol=["N", "N"], write_dir=tmp_path
    )
    assert not (tmp_path / "nohea.hea").exists()
    ann = wfdb.rdann(str(tmp_path / "nohea"), "atr")
    assert ann.fs is None


@pytest.mark.parametrize(
    "resolution, expected",
    [
        ("3.6e2", 360),
        ("3.60E+02", 360),
        ("3600e-1", 360),
        (".36e3", 360),
        ("1e999", None),
        ("1e-999", None),
    ],
)
def test_annotation_time_resolution_with_exponent(tmp_path, resolution, expected):
    """Read the whole number and ignore resolutions that overflow or underflow."""
    path = tmp_path / "beats.atr"
    ann = wfdb.Annotation(
        "beats",
        "atr",
        np.array([0, 360, 720]),
        symbol=['"', "N", "N"],
        aux_note=[f"## time resolution: {resolution}", "", ""],
    )
    wfdb.write_annotations(path, ann, write_fs=False)
    ann = wfdb.read_annotations(path)
    assert ann.fs == expected
    assert ann.sample.tolist() == [360, 720]


@pytest.mark.parametrize("fs", [1.25e-5, 1e-9])
def test_small_annotation_time_resolution_round_trip(tmp_path, fs):
    path = tmp_path / "slow.atr"
    ann = wfdb.Annotation("slow", "atr", np.array([1]), symbol=["N"], fs=fs)
    wfdb.write_annotations(path, ann)
    assert wfdb.read_annotations(path).fs == fs


@pytest.mark.parametrize("fs", [np.nan, np.inf])
def test_nonfinite_annotation_time_resolution(tmp_path, fs):
    ann = wfdb.Annotation("beats", "atr", np.array([1]), symbol=["N"], fs=fs)
    with pytest.raises(ValueError, match="positive finite"):
        wfdb.write_annotations(tmp_path / "beats.atr", ann)


def test_rdann_fs_header_error(tmp_path, monkeypatch):
    """Errors other than a missing header are raised, not ignored."""
    wfdb.wrann("err", "atr", np.array([10, 20]), symbol=["N", "N"], write_dir=tmp_path)

    def rdheader(*args, **kwargs):
        raise wfdb.io._url.NetFileError("502 Error: Bad Gateway", status_code=502)

    monkeypatch.setattr(wfdb.io.record, "rdheader", rdheader)
    with pytest.raises(wfdb.io._url.NetFileError, match="Bad Gateway"):
        wfdb.rdann(str(tmp_path / "err"), "atr")


@pytest.mark.parametrize(
    "label_elements", [None, ["label_store", "symbol", "description"]]
)
def test_apply_range_keeps_every_field_consistent(label_elements):
    """apply_range gives the same result as reading only that range."""
    kwargs = {} if label_elements is None else {"return_label_elements": label_elements}
    ann = wfdb.rdann("sample-data/100", "atr", **kwargs)
    ann.apply_range(sampfrom=600000, sampto=620000)

    expected = wfdb.rdann(
        "sample-data/100", "atr", sampfrom=600000, sampto=620000, **kwargs
    )
    assert ann.ann_len == expected.ann_len == 71
    for field in ["sample", "subtype", "chan", "num"]:
        np.testing.assert_array_equal(getattr(ann, field), getattr(expected, field))
    for field in ["label_store", "symbol", "description", "aux_note"]:
        value, expected_value = getattr(ann, field), getattr(expected, field)
        if expected_value is None:
            # Fields that are not set stay None
            assert value is None
        else:
            assert list(value) == list(expected_value)


@pytest.mark.parametrize(("sampfrom", "sampto"), [(600000, 620000), (10**9, None)])
def test_apply_range_updates_the_label_summary(sampfrom, sampto):
    """A summary made before apply_range counts only the annotations kept."""
    ann = wfdb.rdann("sample-data/100", "atr", summarize_labels=True)
    ann.apply_range(sampfrom=sampfrom, sampto=sampto)

    expected = wfdb.rdann(
        "sample-data/100",
        "atr",
        sampfrom=sampfrom,
        sampto=sampto,
        summarize_labels=True,
    )
    assert ann.contained_labels["n_occurrences"].sum() == ann.ann_len
    pd.testing.assert_frame_equal(
        ann.contained_labels.sort_index(), expected.contained_labels.sort_index()
    )


def test_rdann_sampfrom_without_sampto():
    """rdann with only sampfrom returns the annotations from sampfrom onwards."""
    full = wfdb.rdann("sample-data/100", "atr")
    start = np.searchsorted(full.sample, 600000)
    ann = wfdb.rdann("sample-data/100", "atr", sampfrom=600000)
    np.testing.assert_array_equal(ann.sample, full.sample[start:])
    assert ann.symbol == full.symbol[start:]
    assert ann.ann_len == full.ann_len - start
    shifted = wfdb.rdann("sample-data/100", "atr", sampfrom=600000, shift_samps=True)
    np.testing.assert_array_equal(shifted.sample, full.sample[start:] - 600000)


@pytest.mark.parametrize("sampfrom", [0, 1000])
def test_rdann_sampto_is_not_included(sampfrom):
    """As in rdrecord, rdann returns the annotations before sampto."""
    full = wfdb.rdann("sample-data/100", "atr")
    sampto = int(full.sample[20])
    kept = (full.sample >= sampfrom) & (full.sample < sampto)

    ann = wfdb.rdann("sample-data/100", "atr", sampfrom=sampfrom, sampto=sampto)

    np.testing.assert_array_equal(ann.sample, full.sample[kept])
    assert ann.symbol == list(np.array(full.symbol)[kept])
    # One more sample includes the annotation at the old sampto
    ann = wfdb.rdann("sample-data/100", "atr", sampfrom=sampfrom, sampto=sampto + 1)
    assert ann.sample[-1] == sampto


def test_rdann_and_rdsamp_read_the_same_range(tmp_path):
    """Annotations read with a signal's range index that signal (#470)."""
    wfdb.wrsamp(
        "test",
        fs=250,
        units=["mV"],
        sig_name=["test"],
        p_signal=np.linspace(0, 1, 250)[:, None],
        fmt=["16"],
        write_dir=str(tmp_path),
    )
    wfdb.Annotation(
        record_name="test",
        extension="atr",
        sample=np.array([0, 99, 100, 249]),
        symbol=["N", "N", "N", "N"],
    ).wrann(write_dir=str(tmp_path))
    record_name = str(tmp_path / "test")

    for sampfrom in [0, 50]:
        signal, _ = wfdb.rdsamp(record_name, sampfrom=sampfrom, sampto=100)
        ann = wfdb.rdann(
            record_name, "atr", sampfrom=sampfrom, sampto=100, shift_samps=True
        )
        assert ann.sample[-1] == 99 - sampfrom
        signal[ann.sample]


def test_apply_range_sampto_is_not_included():
    ann = wfdb.Annotation(
        "test", "atr", sample=np.array([10, 20, 30]), symbol=["N", "V", "N"]
    )
    ann.apply_range(sampfrom=10, sampto=30)
    np.testing.assert_array_equal(ann.sample, [10, 20])
    assert ann.symbol == ["N", "V"]


def test_rdann_sampfrom_empty_file(tmp_path):
    """rdann with only sampfrom reads an annotation file with no annotations."""
    # A file that holds only the end-of-file marker
    (tmp_path / "empty.atr").write_bytes(b"\x00\x00")
    ann = wfdb.rdann(str(tmp_path / "empty"), "atr", sampfrom=10)
    assert ann.sample.size == 0


@pytest.mark.parametrize(
    ("sampfrom", "sampto"), [(0, 0), (10, 0), (100, 100), (100, 50)]
)
def test_rdann_sampto_must_be_after_sampfrom(sampfrom, sampto):
    """As in rdrecord, sampto must be greater than sampfrom (0 is not 'no limit')."""
    with pytest.raises(ValueError, match="sampto must be greater than sampfrom"):
        wfdb.rdann("sample-data/100", "atr", sampfrom=sampfrom, sampto=sampto)


def test_rdann_summarize_labels_without_annotations():
    """summarize_labels works when the range holds no annotations."""
    ann = wfdb.rdann("sample-data/100", "atr", sampfrom=10**9, summarize_labels=True)
    assert ann.ann_len == 0
    assert ann.contained_labels.empty
    assert "n_occurrences" in ann.contained_labels.columns


@pytest.mark.parametrize("symbol", ["Z", "AB", "PV2", "ABCD", "LONGSYMBOL"])
def test_wrann_custom_symbol_of_several_characters(tmp_path, symbol):
    """Custom labels may have symbols of more than one character (#411)."""
    custom_labels = pd.DataFrame(
        {"label_store": [42], "symbol": [symbol], "description": ["custom beat"]}
    )
    wfdb.wrann(
        "custom",
        "atr",
        np.array([10, 20, 30]),
        symbol=["N", symbol, "N"],
        custom_labels=custom_labels,
        write_dir=str(tmp_path),
    )

    ann = wfdb.rdann(str(tmp_path / "custom"), "atr")

    np.testing.assert_array_equal(ann.sample, [10, 20, 30])
    assert ann.symbol == ["N", symbol, "N"]
    assert ann.custom_labels.values.tolist() == [[42, symbol, "custom beat"]]


@pytest.mark.parametrize(("description_length", "fits"), [(248, True), (249, False)])
def test_wrann_custom_label_note_fits_in_255_bytes(tmp_path, description_length, fits):
    """A custom label's note ("42 PV2 <description>") has a one-byte length."""
    description = "d" * description_length
    write = functools.partial(
        wfdb.wrann,
        "custom",
        "atr",
        np.array([10]),
        symbol=["PV2"],
        custom_labels=[(42, "PV2", description)],
        write_dir=str(tmp_path),
    )
    if fits:
        write()
        ann = wfdb.rdann(str(tmp_path / "custom"), "atr")
        assert ann.custom_labels.values.tolist() == [[42, "PV2", description]]
    else:
        with pytest.raises(ValueError, match="at most 255 characters"):
            write()
        assert not (tmp_path / "custom.atr").exists()


def test_wrann_custom_label_must_be_latin1(tmp_path):
    with pytest.raises(ValueError, match="Latin-1"):
        wfdb.wrann(
            "custom",
            "atr",
            np.array([10]),
            symbol=["Z"],
            custom_labels=[(42, "Z", "1 \u20ac beat")],
            write_dir=str(tmp_path),
        )
    assert not (tmp_path / "custom.atr").exists()


def test_custom_label_without_description_round_trips(tmp_path):
    """A custom type may define only its number and mnemonic."""
    wfdb.wrann(
        "custom",
        "atr",
        np.array([10, 20]),
        symbol=["X", "Y"],
        custom_labels=[(42, "X", "Arousal"), (43, "Y", None)],
        write_dir=str(tmp_path),
    )
    source = tmp_path / "custom.atr"
    assert b"43 Y" in source.read_bytes()
    assert b"43 Y None" not in source.read_bytes()

    modern = wfdb.read_annotations(
        source, label_fields=["label_store", "symbol", "description"]
    )
    legacy = wfdb.rdann(
        str(tmp_path / "custom"),
        "atr",
        return_label_elements=["label_store", "symbol", "description"],
    )
    for annotation in (modern, legacy):
        assert annotation.custom_labels.values.tolist() == [
            [42, "X", "Arousal"],
            [43, "Y", None],
        ]
        assert annotation.description == ["Arousal", None]

    wfdb.write_annotations(tmp_path / "roundtrip.atr", modern)
    reread = wfdb.read_annotations(tmp_path / "roundtrip.atr")
    assert reread.custom_labels.values.tolist() == modern.custom_labels.values.tolist()
    assert b"43 Y None" not in (tmp_path / "roundtrip.atr").read_bytes()


def test_malformed_custom_label_definition_names_the_line(tmp_path):
    """A malformed definition should not fail with a parser IndexError."""
    wfdb.wrann(
        "custom",
        "atr",
        np.array([10]),
        symbol=["Y"],
        custom_labels=[(43, "Y", None)],
        write_dir=str(tmp_path),
    )
    path = tmp_path / "custom.atr"
    path.write_bytes(path.read_bytes().replace(b"43 Y", b"x3 Y"))

    with pytest.raises(ValueError, match="x3 Y"):
        wfdb.read_annotations(path)
    with pytest.raises(ValueError, match="x3 Y"):
        wfdb.rdann(str(tmp_path / "custom"), "atr")


@pytest.mark.parametrize("fs", [250, None])
def test_comment_at_time_zero_is_kept(tmp_path, fs):
    """A comment at time 0 that is not a definition is an annotation."""
    wfdb.wrann(
        "notes",
        "atr",
        np.array([0, 0, 100]),
        symbol=['"', "+", "N"],
        aux_note=["recording started", "(N", ""],
        fs=fs,
        write_dir=str(tmp_path),
    )

    modern = wfdb.read_annotations(tmp_path / "notes.atr")
    legacy = wfdb.rdann(str(tmp_path / "notes"), "atr")
    for annotation in (modern, legacy):
        assert annotation.sample.tolist() == [0, 0, 100]
        assert annotation.aux_note[:2] == ["recording started", "(N"]
        assert annotation.fs == fs


def test_comment_after_definitions_matches_wfdb_c():
    """Definitions end at the first annotation that is not one.

    ``rdann -r sample-data/03700181 -a gqrsh`` prints 1151 annotations, the
    first being the comment that records the gqrs command line.
    """
    annotation = wfdb.read_annotations("sample-data/03700181.gqrsh")

    assert annotation.fs == 500
    assert len(annotation.sample) == 1151
    assert annotation.sample[0] == 0
    assert annotation.aux_note[0].rstrip("\x00") == "gqrs -H -r 03700181 -o gqrsh"


def test_comment_at_start_of_file_is_kept():
    """A file can start with a comment, with no definitions before it.

    ``sample-data/100.qrs`` (gqrs run without ``-H``) starts with the comment
    that records the gqrs command line. WFDB C's ``rdann`` drops it, as it
    treats any comment at the start of a file as a definition; this is one of
    the specification's listed differences from WFDB C.
    """
    annotation = wfdb.read_annotations("sample-data/100.qrs")

    assert len(annotation.sample) == 2274
    assert annotation.sample[0] == 0
    assert annotation.symbol[0] == '"'
    assert annotation.aux_note[0].rstrip("\x00") == "gqrs -r 100"


def test_non_ascii_digit_does_not_start_a_definition(tmp_path):
    """Only ASCII digits start a type number, as in WFDB C's ``isdigit``.

    Without a time resolution, the comment is the first annotation, so it
    would be read as a definition if ``²`` counted as a digit.
    """
    wfdb.wrann(
        "record",
        "atr",
        np.array([0, 100]),
        symbol=['"', "N"],
        aux_note=["\u00b2 leads detached", ""],
        write_dir=str(tmp_path),
    )

    annotation = wfdb.read_annotations(str(tmp_path / "record.atr"))

    assert annotation.sample.tolist() == [0, 100]
    assert annotation.aux_note[0] == "\u00b2 leads detached"


def test_type_definition_outside_a_table_is_applied():
    """A definition at time 0 applies without a table, as in WFDB C."""
    legacy = wfdb.rdann("sample-data/12726", "wabp")
    modern = wfdb.read_annotations("sample-data/12726.wabp")
    for annotation in (legacy, modern):
        assert annotation.custom_labels.values.tolist() == [[42, "CAL", "Calibration"]]
        assert annotation.symbol.count("CAL") == 45
        assert not any(pd.isna(symbol) for symbol in annotation.symbol[:200])


def test_invalid_definitions_outside_a_table_are_ignored(tmp_path):
    """Only valid definitions of types 1 to 49 apply outside a table."""
    wfdb.wrann(
        "loose",
        "atr",
        np.array([0, 0, 0, 10]),
        symbol=['"', '"', '"', "N"],
        aux_note=["60 Z Out of range", "42", "42 X Thing", ""],
        write_dir=str(tmp_path),
    )
    annotation = wfdb.read_annotations(tmp_path / "loose.atr")
    assert annotation.custom_labels.values.tolist() == [[42, "X", "Thing"]]
    assert annotation.sample.tolist() == [10]
    assert annotation.symbol == ["N"]


def test_custom_labels_are_a_dataframe_with_only_label_store():
    """Keeping only label_store does not change the type of custom_labels."""
    annotation = wfdb.rdann(
        "sample-data/12726", "wabp", return_label_elements=["label_store"]
    )
    assert isinstance(annotation.custom_labels, pd.DataFrame)
    assert annotation.custom_labels.values.tolist() == [[42, "CAL", "Calibration"]]


def test_truncated_annotation_file_names_the_file_and_byte(tmp_path):
    """A truncated annotation file fails with one clear, named error.

    Write random annotations, read them back whole, then read the same file cut
    at every byte. A cut that happens to end on a complete annotation may still
    read; every other cut must raise ValueError naming the file and the byte
    where reading stopped, never the IndexError or reshape error a raw read
    produces.
    """
    rng = np.random.default_rng(20261220)
    n_ann = 12
    sample = np.cumsum(rng.integers(1, 400, n_ann)).astype(np.int64)
    symbols = np.array(list("NVA|+~"))[rng.integers(0, 6, n_ann)]
    notes = [f"note {i}" if rng.random() < 0.5 else None for i in range(n_ann)]
    record_name = "trunc"
    wfdb.wrann(
        record_name,
        "atr",
        sample,
        symbols,
        fs=250,
        aux_note=notes,
        write_dir=str(tmp_path),
    )
    path = tmp_path / f"{record_name}.atr"
    raw = path.read_bytes()

    whole = wfdb.read_annotations(str(path))
    assert list(whole.sample) == list(sample)
    assert list(whole.symbol) == list(symbols)
    assert list(whole.aux_note) == [note or "" for note in notes]

    for cut in range(1, len(raw)):
        path.write_bytes(raw[:cut])
        try:
            wfdb.read_annotations(str(path))
        except ValueError as error:
            message = str(error)
            assert f"{record_name}.atr" in message, message
            offset = int(re.search(r"byte (\d+)", message).group(1))
            # the offset is where the incomplete annotation starts, so it has
            # to fall inside the part of the file that is still there
            assert 0 <= offset < cut, (cut, message)
        # Any other exception type propagates and fails the test.
    path.write_bytes(raw)
