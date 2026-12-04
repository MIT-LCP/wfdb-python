"""The modern writers require a choice when signal skew is present."""

import copy
import pickle

import numpy as np
import pytest

import wfdb
from tests._legacy_reader import read_mutable_record


def _write(writer, source, path, alignment=None):
    if writer == "write_record":
        wfdb.write_record(path, source, signal_alignment=alignment)
    else:
        source.write(path, signal_alignment=alignment)


@pytest.mark.parametrize("writer", ["write_record", "write", "signal_read"])
@pytest.mark.parametrize("layout", ["uniform", "expanded"])
@pytest.mark.parametrize("kind", ["physical", "digital"])
def test_skew_requires_choice_before_writing(tmp_path, writer, layout, kind):
    """All modern writers reject an omitted choice without making files."""
    if writer == "signal_read":
        source = wfdb.read_record(
            "sample-data/100skew", stop=20, kind=kind, layout=layout
        )
    else:
        source = read_mutable_record(
            "sample-data/100skew", stop=20, kind=kind, layout=layout
        )
    path = tmp_path / "copy"
    with pytest.raises(ValueError, match="Nonzero skew requires signal_alignment") as e:
        _write(writer, source, path)
    assert "'aligned'" in str(e.value)
    assert "'raw'" in str(e.value)
    assert "signal_alignment='raw'" in str(e.value)
    assert "channel 1 (V5) has skew 3" in str(e.value)
    assert list(tmp_path.iterdir()) == []

    _write(writer, source, path, "aligned")
    assert all(channel.skew in (None, 0) for channel in wfdb.read_header(path).signals)


@pytest.mark.parametrize("writer", ["write_record", "write", "signal_read"])
def test_unskewed_values_do_not_need_choice(tmp_path, writer):
    """An explicit choice is optional when no selected channel has skew."""
    if writer == "signal_read":
        source = wfdb.read_record(
            "sample-data/100skew",
            stop=20,
            channels=[0],
            kind="digital",
            layout="uniform",
        )
    else:
        source = read_mutable_record(
            "sample-data/100skew",
            layout="uniform",
            stop=20,
            channels=[0],
            kind="digital",
        )
    _write(writer, source, tmp_path / "copy")
    _write(writer, source, tmp_path / "explicit", "raw")


@pytest.mark.parametrize("writer", ["write_record", "write", "signal_read"])
def test_raw_full_read_retains_skew(tmp_path, writer):
    """A raw declaration preserves source skew and aligned samples."""
    if writer == "signal_read":
        source = wfdb.read_record(
            "sample-data/100skew",
            kind="digital",
            layout="uniform",
            signal_alignment="raw",
        )
    else:
        source = read_mutable_record(
            "sample-data/100skew",
            layout="uniform",
            kind="digital",
            signal_alignment="raw",
        )
    path = tmp_path / "copy"
    _write(writer, source, path, "raw")
    assert wfdb.read_header(path).signals[1].skew == 3
    expected = read_mutable_record(
        "sample-data/100skew", layout="uniform", kind="digital"
    )
    actual = read_mutable_record(path, layout="uniform", kind="digital")
    np.testing.assert_array_equal(actual.d_signal, expected.d_signal)


def test_signal_read_in_place_replacement_requires_choice(tmp_path):
    """A frozen wrapper does not make its NumPy arrays immutable."""
    aligned = wfdb.read_record(
        "sample-data/100skew", stop=20, kind="digital", layout="uniform"
    )
    raw = wfdb.read_record(
        "sample-data/100skew",
        stop=20,
        kind="digital",
        layout="uniform",
        signal_alignment="raw",
    )
    aligned.signals.values[:] = raw.signals.values
    with pytest.raises(ValueError, match="Nonzero skew requires signal_alignment"):
        aligned.write(tmp_path / "copy")
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize("copy_mode", ["copy", "deepcopy", "pickle"])
def test_copied_skewed_records_still_require_choice(tmp_path, copy_mode):
    """Copying an aligned read cannot erase the explicit write contract."""
    source = read_mutable_record(
        "sample-data/100skew", layout="uniform", stop=20, kind="digital"
    )
    copied = {
        "copy": lambda: copy.copy(source),
        "deepcopy": lambda: copy.deepcopy(source),
        "pickle": lambda: pickle.loads(pickle.dumps(source)),
    }[copy_mode]()
    with pytest.raises(ValueError, match="Nonzero skew requires signal_alignment"):
        copied.write(tmp_path / "copy")
    copied.write(tmp_path / "copy", signal_alignment="aligned")


def test_hand_built_skewed_record_requires_choice(tmp_path):
    """The contract applies without source-read provenance too."""
    source = wfdb.Record(
        record_name="manual",
        fs=100,
        n_sig=1,
        sig_len=5,
        sig_name=["I"],
        units=["mV"],
        fmt=["16"],
        adc_gain=[200.0],
        baseline=[0],
        skew=[1],
        d_signal=np.array([[0], [1], [2], [3], [4]], dtype=np.int16),
    )
    with pytest.raises(ValueError, match="Nonzero skew requires signal_alignment"):
        wfdb.write_record(tmp_path / "copy", source)
    wfdb.write_record(tmp_path / "copy", source, signal_alignment="raw")
    assert wfdb.read_header(tmp_path / "copy").signals[0].skew == 1


@pytest.mark.parametrize("layout", ["uniform", "expanded"])
@pytest.mark.parametrize("copy_mode", ["copy", "deepcopy", "pickle"])
def test_converted_signal_read_keeps_skew_contract(tmp_path, layout, copy_mode):
    """Conversion and copying preserve the requirement for mutable values."""
    source = wfdb.read_record(
        "sample-data/100skew", stop=20, kind="digital", layout=layout
    ).to_physical()
    source = {
        "copy": lambda: copy.copy(source),
        "deepcopy": lambda: copy.deepcopy(source),
        "pickle": lambda: pickle.loads(pickle.dumps(source)),
    }[copy_mode]()
    with pytest.raises(ValueError, match="Nonzero skew requires signal_alignment"):
        source.write(tmp_path / "copy")
    source.write(tmp_path / "copy", signal_alignment="aligned")
