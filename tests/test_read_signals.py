"""Tests for the concise, structured signal reader."""

import numpy as np
import pytest

import wfdb


@pytest.mark.parametrize("kind", ["physical", "digital"])
@pytest.mark.parametrize("layout", ["uniform", "expanded"])
def test_deprecated_signal_values_alias(kind, layout):
    """The previous name warns and returns the same selected values."""
    options = dict(
        layout=layout,
        kind=kind,
        start=3,
        stop=7,
        channel_names=["II", "ABP"],
    )
    path = "sample-data/mixedsignals"
    expected = wfdb.read_signals(path, **options)
    with pytest.warns(DeprecationWarning, match="use read_signals instead"):
        actual = wfdb.read_signal_values(path, **options)

    assert isinstance(actual, wfdb.SignalRead)
    assert actual.metadata == expected.metadata
    assert actual.source_segments == expected.source_segments
    assert actual.signals.kind == kind
    if layout == "uniform":
        assert isinstance(actual.signals, wfdb.UniformSignals)
        np.testing.assert_array_equal(actual.signals.values, expected.signals.values)
    else:
        assert isinstance(actual.signals, wfdb.ExpandedSignals)
        assert actual.signals.samples_per_frame == expected.signals.samples_per_frame
        for values, other in zip(actual.signals.values, expected.signals.values):
            np.testing.assert_array_equal(values, other)


def test_read_signals_requires_layout_and_keeps_rdsamp_result():
    """The new reader makes layout explicit without changing the legacy tuple."""
    with pytest.raises(TypeError, match="required keyword-only argument: 'layout'"):
        wfdb.read_signals("sample-data/100")

    read = wfdb.read_signals("sample-data/100", layout="uniform", stop=3)
    old_values, old_fields = wfdb.rdsamp("sample-data/100", sampto=3)
    np.testing.assert_array_equal(read.signals.values, old_values)
    assert read.metadata.fs == old_fields["fs"]
    assert [signal.name for signal in read.metadata.signals] == old_fields["sig_name"]
