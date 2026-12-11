"""Direct cohesion checks retain errors on incomplete Record objects."""

import numpy as np
import pytest

import wfdb


@pytest.mark.parametrize("expanded", [False, True])
def test_signal_cohesion_without_channel_count(expanded):
    """An unset n_sig keeps its error and expanded default mutation."""
    record = wfdb.Record(
        n_sig=None,
        sig_len=2,
        fmt=["16"],
        samps_per_frame=[None],
        d_signal=np.array([[1], [2]], dtype=np.int16),
        e_d_signal=[np.array([1, 2], dtype=np.int16)],
    )
    message = (
        "n_sig does not match the length of e_d_signal"
        if expanded
        else "sig_len and n_sig do not match shape of d_signal"
    )
    with pytest.raises(ValueError, match=message):
        record._check_sig_cohesion([], expanded)
    assert record.samps_per_frame == ([1] if expanded else [None])


def test_header_cohesion_without_channel_count():
    """The existing comparison error occurs before reading signal fields."""
    record = wfdb.Record(n_sig=None, file_name=["x.dat"], fmt=["16"])
    with pytest.raises(TypeError, match="'>' not supported"):
        record._check_field_cohesion([], ["fmt"])
