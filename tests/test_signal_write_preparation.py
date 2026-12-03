"""Write a selected signal view without copying its loaded values."""

import numpy as np
import pytest

import wfdb
from wfdb.io.record import _WriteModel


@pytest.mark.parametrize("kind", ["physical", "digital"])
@pytest.mark.parametrize("layout", ["uniform", "expanded"])
def test_signal_read_write_shares_values_during_preparation(
    tmp_path, monkeypatch, kind, layout
):
    """Preparation can share arrays while writing leaves the view unchanged."""
    read = wfdb.read_signals("sample-data/100", stop=64, kind=kind, layout=layout)
    selected = read.signals.values if layout == "expanded" else (read.signals.values,)
    originals = [np.asarray(values).copy() for values in selected]
    field = ("e_" if layout == "expanded" else "") + (
        "p_signal" if kind == "physical" else "d_signal"
    )
    original_write = _WriteModel.write
    calls = []

    def inspect_write(model, *args, **kwargs):
        values = getattr(model, field)
        prepared = values if layout == "expanded" else (values,)
        assert len(prepared) == len(selected)
        assert all(
            np.shares_memory(current, original)
            for current, original in zip(prepared, selected)
        )
        calls.append(True)
        return original_write(model, *args, **kwargs)

    monkeypatch.setattr(_WriteModel, "write", inspect_write)
    read.write(tmp_path / "copy")

    assert calls == [True]
    for values, original in zip(selected, originals):
        np.testing.assert_array_equal(np.asarray(values), original)
    reread = wfdb.read_signals(tmp_path / "copy", kind=kind, layout=layout)
    actual = reread.signals.values if layout == "expanded" else (reread.signals.values,)
    for values, original in zip(actual, originals):
        np.testing.assert_array_equal(np.asarray(values), original)


@pytest.mark.parametrize("kind", ["physical", "digital"])
@pytest.mark.parametrize("layout", ["uniform", "expanded"])
def test_flattened_signal_write_leaves_source_unchanged(tmp_path, kind, layout):
    """Flattened write preparation cannot edit the retained read record."""
    read = wfdb.read_signals(
        "sample-data/multi-segment/041s/041s",
        stop=20,
        kind=kind,
        layout=layout,
    )
    values = read.signals.values if layout == "expanded" else (read.signals.values,)
    originals = [np.asarray(array).copy() for array in values]
    fields = {
        name: list(getattr(read._record, name))
        for name in ("fmt", "file_name", "adc_gain", "baseline", "units")
        if getattr(read._record, name) is not None
    }

    read.write(tmp_path / "copy")

    for array, original in zip(values, originals):
        np.testing.assert_array_equal(np.asarray(array), original)
    for name, original in fields.items():
        assert getattr(read._record, name) == original
