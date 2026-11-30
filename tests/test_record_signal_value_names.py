"""Readable aliases for a Record's four signal value forms."""

import copy
import pickle

import numpy as np
import pytest

import wfdb


@pytest.mark.parametrize(
    ("old_name", "new_name", "kind", "layout"),
    [
        ("p_signal", "physical_signals", "physical", "uniform"),
        ("d_signal", "digital_signals", "digital", "uniform"),
        ("e_p_signal", "expanded_physical_signals", "physical", "expanded"),
        ("e_d_signal", "expanded_digital_signals", "digital", "expanded"),
    ],
)
def test_read_signal_aliases_share_the_loaded_values(old_name, new_name, kind, layout):
    record = wfdb.read_record(
        "sample-data/mixedsignals", stop=4, kind=kind, layout=layout
    )
    values = getattr(record, old_name)
    assert getattr(record, new_name) is values
    assert new_name not in vars(record)
    assert record.metadata.loaded_forms == (f"{kind}_{layout}",)

    replacement = copy.deepcopy(values)
    setattr(record, new_name, replacement)
    assert getattr(record, old_name) is replacement
    setattr(record, old_name, values)
    assert getattr(record, new_name) is values


@pytest.mark.parametrize(
    ("old_name", "new_name", "values"),
    [
        ("p_signal", "physical_signals", np.array([[1.0]])),
        ("d_signal", "digital_signals", np.array([[1]])),
        ("e_p_signal", "expanded_physical_signals", [np.array([1.0])]),
        ("e_d_signal", "expanded_digital_signals", [np.array([1])]),
    ],
)
def test_constructor_accepts_either_signal_name(old_name, new_name, values):
    record = wfdb.Record(**{new_name: values})
    assert getattr(record, old_name) is values
    assert getattr(record, new_name) is values

    for restored in (copy.copy(record), pickle.loads(pickle.dumps(record))):
        assert getattr(restored, old_name) is getattr(restored, new_name)

    with pytest.raises(TypeError, match=f"both {old_name} and {new_name}"):
        wfdb.Record(**{old_name: values, new_name: values})


def test_all_signal_forms_can_coexist_and_remain_independent():
    record = wfdb.Record(
        physical_signals=np.array([[1.0]]),
        digital_signals=np.array([[2]]),
        expanded_physical_signals=[np.array([3.0])],
        expanded_digital_signals=[np.array([4])],
    )
    assert record.metadata.loaded_forms == (
        "physical_uniform",
        "digital_uniform",
        "physical_expanded",
        "digital_expanded",
    )
    record.physical_signals[0, 0] = 5.0
    assert record.p_signal[0, 0] == 5.0
    assert record.digital_signals[0, 0] == 2


@pytest.mark.parametrize("layout", ["uniform", "expanded"])
def test_digital_signal_alias_can_be_written(tmp_path, layout):
    record = wfdb.read_record(
        "sample-data/mixedsignals", stop=4, kind="digital", layout=layout
    )
    values = (
        record.digital_signals
        if layout == "uniform"
        else record.expanded_digital_signals
    )
    record.write(tmp_path / "copy", kind="digital", layout=layout)
    reread = wfdb.read_record(tmp_path / "copy", kind="digital", layout=layout)
    actual = (
        reread.digital_signals
        if layout == "uniform"
        else reread.expanded_digital_signals
    )
    if layout == "uniform":
        np.testing.assert_array_equal(actual, values)
    else:
        for channel_actual, channel_expected in zip(actual, values):
            np.testing.assert_array_equal(channel_actual, channel_expected)
