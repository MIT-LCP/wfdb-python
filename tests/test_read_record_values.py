"""Selected signal values returned by the record reader."""

import numpy as np
import pytest

import wfdb
from tests._legacy_reader import read_mutable_record


@pytest.mark.parametrize("kind", ["physical", "digital"])
@pytest.mark.parametrize("layout", ["uniform", "expanded"])
def test_read_record_returns_selected_values(kind, layout):
    """The reader returns selected values and metadata in either layout."""
    options = dict(
        layout=layout,
        kind=kind,
        start=3,
        stop=7,
        channel_names=["II", "ABP"],
    )
    path = "sample-data/mixedsignals"
    actual = wfdb.read_record(path, **options)
    expected = read_mutable_record(path, **options)

    assert isinstance(actual, wfdb.RecordData)
    assert actual.metadata.n_frames == expected.sig_len
    assert [signal.name for signal in actual.metadata.signals] == expected.sig_name
    assert actual.source_segments == ()
    assert actual.signals.kind == kind
    if layout == "uniform":
        assert isinstance(actual.signals, wfdb.UniformSignals)
        expected_values = expected.p_signal if kind == "physical" else expected.d_signal
        np.testing.assert_array_equal(actual.signals.values, expected_values)
    else:
        assert isinstance(actual.signals, wfdb.ExpandedSignals)
        assert actual.signals.samples_per_frame == tuple(expected.samps_per_frame)
        expected_values = (
            expected.e_p_signal if kind == "physical" else expected.e_d_signal
        )
        for values, other in zip(actual.signals.values, expected_values):
            np.testing.assert_array_equal(values, other)


def test_provisional_reader_name_is_removed():
    """Only the final reader name is exported."""
    assert not hasattr(wfdb, "read_signal_values")
    assert not hasattr(wfdb.io, "read_signal_values")


def test_read_record_requires_layout_and_keeps_rdsamp_result():
    """The new reader makes layout explicit without changing the legacy tuple."""
    with pytest.raises(TypeError, match="required keyword-only argument: 'layout'"):
        wfdb.read_record("sample-data/100")

    read = wfdb.read_record("sample-data/100", layout="uniform", stop=3)
    old_values, old_fields = wfdb.rdsamp("sample-data/100", sampto=3)
    np.testing.assert_array_equal(read.signals.values, old_values)
    assert read.metadata.fs == old_fields["fs"]
    assert [signal.name for signal in read.metadata.signals] == old_fields["sig_name"]
