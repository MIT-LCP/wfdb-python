"""Read SignalRead objects pickled by wfdb 5.17.0."""

import pickle
from pathlib import Path

import numpy as np
import pytest

import wfdb

FIXTURES = Path(__file__).parent / "fixtures" / "signal_read_v5_17"
CASES = (
    ("physical_uniform", "physical", "uniform"),
    ("physical_expanded", "physical", "expanded"),
    ("digital_uniform", "digital", "uniform"),
    ("digital_expanded", "digital", "expanded"),
    ("digital_multi_segment", "digital", "uniform"),
)


@pytest.mark.filterwarnings("error::DeprecationWarning")
@pytest.mark.parametrize(("name", "kind", "layout"), CASES)
def test_v5_17_signal_read_pickle_remains_usable(tmp_path, name, kind, layout):
    """Old state supports provenance, conversions, projection, and writing."""
    read = pickle.loads((FIXTURES / f"{name}.pkl").read_bytes())
    assert isinstance(read, wfdb.RecordData)
    assert read.signals.kind == kind
    assert (
        "expanded" if isinstance(read.signals.values, tuple) else "uniform"
    ) == layout
    assert read._model is None
    assert "_record" not in vars(read)
    assert read._record_adapter is not None

    # v5.17.0 discarded this provenance when pickling. Loading must not
    # fabricate source information that was never saved.
    assert read.source_header is None
    assert read.source_signal_header is None
    assert read.source_selection is None
    if name == "digital_multi_segment":
        assert [
            (segment.name, segment.start, segment.stop)
            for segment in read.source_segments
        ] == [
            ("v102s_1", 0, 4),
            ("v102s_2", 4, 8),
        ]
    saved_again = pickle.loads(pickle.dumps(read, protocol=4))
    assert saved_again._model is None
    assert saved_again.source_header is None
    assert saved_again.to_legacy_record().n_sig == read.metadata.n_signals

    physical = read.to_physical()
    digital = read.to_digital()
    assert physical.signals.kind == "physical"
    assert digital.signals.kind == "digital"
    assert physical.metadata.n_frames == read.metadata.n_frames
    assert digital.metadata.n_signals == read.metadata.n_signals
    assert read.to_legacy_record().n_sig == read.metadata.n_signals

    destination = tmp_path / name
    read.write(destination)
    restored = wfdb.read_signals(destination, kind=kind, layout=layout)
    assert restored.metadata.n_frames == read.metadata.n_frames
    original_values = read.signals.values
    restored_values = restored.signals.values
    original_arrays = (
        original_values if isinstance(original_values, tuple) else (original_values,)
    )
    restored_arrays = (
        restored_values if isinstance(restored_values, tuple) else (restored_values,)
    )
    for original, result in zip(original_arrays, restored_arrays):
        if kind == "digital":
            np.testing.assert_array_equal(result, original)
        else:
            np.testing.assert_allclose(result, original, atol=0.01)


def test_current_signal_read_pickle_keeps_model_and_source():
    """The compatibility hook does not change newly saved reads."""
    read = wfdb.read_signals(
        "sample-data/100", kind="digital", layout="uniform", stop=5
    )
    loaded = pickle.loads(pickle.dumps(read, protocol=4))
    assert loaded._model is not None
    assert loaded.source_header == read.source_header
    assert loaded.source_selection == read.source_selection
    np.testing.assert_array_equal(loaded.signals.values, read.signals.values)
