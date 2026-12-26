"""Deprecation warnings for the legacy function names."""

import pickle
import warnings
from pathlib import Path

import numpy as np
import pytest

import wfdb
from wfdb import processing

SAMPLE = "sample-data/100"


def legacy_calls(tmp_path):
    """Each legacy name, the name it points to, and a call that uses it."""
    record = wfdb.rdrecord(SAMPLE, sampto=10)
    annotation = wfdb.read_annotations(SAMPLE + ".atr", stop=2000)
    return [
        ("rdrecord", "read_record", lambda: wfdb.rdrecord(SAMPLE, sampto=10)),
        ("rdsamp", "read_record", lambda: wfdb.rdsamp(SAMPLE, sampto=10)),
        ("rdann", "read_annotations", lambda: wfdb.rdann(SAMPLE, "atr", sampto=10)),
        ("Record.wrsamp", "Record.write", lambda: record.wrsamp(write_dir=tmp_path)),
        (
            "Annotation.wrann",
            "Annotation.write",
            lambda: annotation.wrann(write_dir=str(tmp_path)),
        ),
        ("show_ann_labels", "show_annotation_labels", wfdb.show_ann_labels),
        ("show_ann_classes", "show_annotation_classes", wfdb.show_ann_classes),
        ("Comparitor", "Comparator", lambda: processing.Comparitor),
        (
            "sigavg",
            "average_beats",
            lambda: processing.sigavg(SAMPLE, "atr", stop_time=5, return_df=True),
        ),
    ]


def test_each_legacy_name_warns_once_at_the_callers_line(tmp_path, capsys):
    for old, new, call in legacy_calls(tmp_path):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            call()
        notices = [w for w in caught if w.category is DeprecationWarning]
        assert len(notices) == 1, old
        assert str(notices[0].message).startswith(
            f"{old} is deprecated; use {new} instead"
        )
        assert Path(notices[0].filename) == Path(__file__), old


@pytest.mark.parametrize(
    ("name", "call"),
    [
        ("get_record_list", lambda: wfdb.get_record_list("mitdb/1.0.0", ["100"])),
        ("dl_database", None),
        ("get_dbs", None),
    ],
)
def test_download_names_are_deprecated(name, call):
    """The download helpers are wrapped without needing network access."""
    function = getattr(wfdb, name)
    assert function.__wrapped__ is not None
    if call is not None:
        with pytest.warns(DeprecationWarning, match=f"{name} is deprecated"):
            call()


def test_newer_api_and_internal_legacy_calls_do_not_warn(tmp_path):
    """The package's own use of legacy implementations stays silent."""
    multi = wfdb.rdrecord("sample-data/multi-segment/041s/041s", sampto=10, m2s=False)
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        record = wfdb.read_record(SAMPLE, layout="uniform", stop=10)
        wfdb.read_record(SAMPLE, layout="uniform", stop=10)
        wfdb.read_header(SAMPLE)
        annotation = wfdb.read_annotations(SAMPLE + ".atr", stop=2000)
        wfdb.write_record(tmp_path / "record", record)
        record.write(tmp_path / "copy")
        wfdb.write_annotations(tmp_path / "copy.atr", annotation)
        annotation.write(tmp_path / "other.atr")
        wfdb.merge_annotations(annotation, annotation)
        wfdb.mrgann(SAMPLE + ".atr", SAMPLE + ".qrs")
        processing.ann2rr(SAMPLE, "atr")
        processing.bxb_record(SAMPLE, "atr", "qrs")
        processing.compare_annotations(np.array([10, 20]), np.array([11, 19]), 2)
        multi.wrsamp(write_dir=tmp_path)


def test_names_without_a_complete_replacement_do_not_warn(tmp_path):
    """rdheader and the module-level writers have no full replacement yet."""
    record = wfdb.read_record(SAMPLE, layout="uniform", stop=10)
    annotation = wfdb.read_annotations(SAMPLE + ".atr", stop=2000)
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        wfdb.rdheader(SAMPLE)
        wfdb.rdheader("sample-data/multi-segment/041s/041s", rd_segments=True)
        wfdb.wrsamp(
            "copy",
            fs=360,
            units=["mV"],
            sig_name=["MLII"],
            p_signal=record.signals.values[:, :1],
            fmt=["16"],
            write_dir=str(tmp_path),
        )
        wfdb.wrann(
            "copy",
            "atr",
            annotation.sample,
            symbol=annotation.symbol,
            write_dir=str(tmp_path),
        )


@pytest.mark.parametrize("module", ["wfdb.processing", "wfdb.processing.evaluate"])
def test_star_imports_still_provide_comparitor(module):
    """A star import keeps the legacy name and warns at the import."""
    namespace = {}
    with pytest.warns(DeprecationWarning, match="Comparitor is deprecated"):
        exec(f"from {module} import *", namespace)
    assert namespace["Comparitor"] is processing.Comparator


def test_old_comparitor_pickles_still_load():
    with pytest.warns(DeprecationWarning, match="Comparitor is deprecated"):
        cls = pickle.loads(b"cwfdb.processing.evaluate\nComparitor\n.")
    assert cls is processing.Comparator
