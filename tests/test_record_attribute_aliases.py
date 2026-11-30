"""Readable aliases for mutable Record and MultiRecord fields."""

import copy
import pickle

import pytest

import wfdb


@pytest.mark.parametrize("record_type", [wfdb.Record, wfdb.MultiRecord])
def test_constructor_aliases_use_one_underlying_value(record_type):
    """The new names share storage with the established attributes."""
    names = ["I", "II"]
    record = record_type(n_signals=2, signal_names=names)
    assert record.n_signals == record.n_sig == 2
    assert record.signal_names is record.sig_name is names
    assert "n_signals" not in vars(record)
    assert "signal_names" not in vars(record)

    record.signal_names.append("III")
    record.n_signals = 3
    assert record.sig_name == ["I", "II", "III"]
    assert record.n_sig == 3

    replacement = ["V1"]
    record.sig_name = replacement
    record.n_sig = 1
    assert record.signal_names is replacement
    assert record.n_signals == 1


@pytest.mark.parametrize("record_type", [wfdb.Record, wfdb.MultiRecord])
def test_constructor_rejects_both_spellings(record_type):
    """Conflicting keyword spellings fail instead of silently choosing one."""
    with pytest.raises(TypeError, match="both n_sig and n_signals"):
        record_type(n_sig=1, n_signals=2)
    with pytest.raises(TypeError, match="both sig_name and signal_names"):
        record_type(sig_name=["I"], signal_names=["II"])


@pytest.mark.parametrize("record_type", [wfdb.Record, wfdb.MultiRecord])
def test_aliases_survive_copy_and_pickle(record_type):
    """Copies and saved records still hold only the legacy storage fields."""
    original = record_type(n_signals=1, signal_names=["I"])
    for record in (
        copy.copy(original),
        copy.deepcopy(original),
        pickle.loads(pickle.dumps(original)),
    ):
        assert record.n_signals == record.n_sig == 1
        assert record.signal_names == record.sig_name == ["I"]
        assert "n_signals" not in vars(record)
        assert "signal_names" not in vars(record)


def test_aliases_reflect_selected_reads_and_record_metadata():
    """Selection and later edits remain visible through both public views."""
    record = wfdb.read_record("sample-data/100", stop=4, channels=[1])
    assert record.n_signals == record.metadata.n_signals == 1
    assert record.signal_names == ["V5"]
    record.signal_names = ["ECG"]
    assert record.sig_name == ["ECG"]
    assert record.metadata.signals[0].name == "ECG"
    assert record.source_header.signals[1].name == "V5"


def test_signal_names_alias_is_used_when_writing(tmp_path):
    """Changing the readable name changes the signal line written to disk."""
    record = wfdb.read_record("sample-data/100", stop=4)
    record.signal_names = ["ECG", "V5"]
    path = tmp_path / "renamed"
    record.write(path)
    header = wfdb.read_header(path)
    assert [signal.name for signal in header.signals] == ["ECG", "V5"]
