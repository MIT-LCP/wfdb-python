"""Readable processing keywords alongside established positional calls."""

import copy
import inspect
import pickle

import numpy as np
import pytest

import wfdb
from wfdb import processing
from wfdb.processing.basic import smooth
from wfdb.processing.peaks import shift_peaks


@pytest.mark.parametrize(
    ("function", "kwargs"),
    [
        (processing.find_peaks, {}),
        (processing.find_local_peaks, {"radius": 1}),
        (
            processing.correct_peaks,
            {
                "peak_inds": np.array([2]),
                "search_radius": 1,
                "smooth_window_size": 3,
                "peak_dir": "up",
            },
        ),
        (
            shift_peaks,
            {"peak_inds": np.array([2]), "search_radius": 1, "peak_up": True},
        ),
        (processing.normalize_bound, {}),
        (smooth, {"window_size": 3}),
    ],
)
def test_signal_keyword_and_positional_calls_match(function, kwargs):
    signal = np.array([0.0, 1.0, 2.0, 1.0, 0.0])
    positional = function(signal, **kwargs)
    old_keyword = function(sig=signal, **kwargs)
    new_keyword = function(signal=signal, **kwargs)
    if isinstance(new_keyword, tuple):
        for expected, old, new in zip(positional, old_keyword, new_keyword):
            np.testing.assert_array_equal(expected, old)
            np.testing.assert_array_equal(expected, new)
    else:
        np.testing.assert_array_equal(positional, old_keyword)
        np.testing.assert_array_equal(positional, new_keyword)

    with pytest.raises(TypeError, match="both sig and signal"):
        function(sig=signal, signal=signal, **kwargs)
    assert "signal" in inspect.signature(function).parameters
    assert "sig" not in inspect.signature(function).parameters


def test_qrs_detectors_accept_signal_keyword():
    signal = wfdb.read_record("sample-data/100", stop=4000, channels=[0]).p_signal[:, 0]
    xqrs = processing.XQRS(signal=signal, fs=360)
    legacy = processing.XQRS(sig=signal, fs=360)
    assert xqrs.sig is legacy.sig is signal
    assert "signal" in inspect.signature(processing.XQRS).parameters

    with pytest.raises(TypeError, match="both sig and signal"):
        processing.XQRS(sig=signal, signal=signal, fs=360)

    detected = processing.xqrs_detect(signal=signal, fs=360, verbose=False)
    np.testing.assert_array_equal(
        detected, processing.xqrs_detect(sig=signal, fs=360, verbose=False)
    )
    np.testing.assert_array_equal(
        detected, processing.xqrs_detect(signal, 360, verbose=False)
    )
    with pytest.raises(TypeError, match="both sig and signal"):
        processing.xqrs_detect(sig=signal, signal=signal, fs=360)
    assert "signal" in inspect.signature(processing.xqrs_detect).parameters

    gqrs = processing.gqrs_detect(signal=signal, fs=360)
    np.testing.assert_array_equal(gqrs, processing.gqrs_detect(sig=signal, fs=360))
    with pytest.raises(TypeError, match="both sig and signal"):
        processing.gqrs_detect(sig=signal, signal=signal, fs=360)
    assert "signal" in inspect.signature(processing.gqrs_detect).parameters


def test_xqrs_qrs_indices_shares_legacy_array_after_detection():
    signal = wfdb.read_record("sample-data/100", stop=4000, channels=[0]).p_signal[:, 0]
    detector = processing.XQRS(signal=signal, fs=360)
    detector.detect(verbose=False)
    assert detector.qrs_indices is detector.qrs_inds
    assert "qrs_indices" not in vars(detector)

    for saved in (copy.copy(detector), pickle.loads(pickle.dumps(detector))):
        assert saved.qrs_indices is saved.qrs_inds

    replacement = np.array([100, 200])
    detector.qrs_indices = replacement
    assert detector.qrs_inds is replacement
    detector.qrs_inds = np.array([300])
    assert detector.qrs_indices.tolist() == [300]


def test_compute_hr_accepts_qrs_indices_keyword():
    indices = np.array([0, 2, 6, 12])
    expected = processing.compute_hr(14, indices, 60)
    np.testing.assert_array_equal(
        processing.compute_hr(sig_len=14, qrs_inds=indices, fs=60), expected
    )
    np.testing.assert_array_equal(
        processing.compute_hr(sig_len=14, qrs_indices=indices, fs=60), expected
    )
    with pytest.raises(TypeError, match="both qrs_inds and qrs_indices"):
        processing.compute_hr(14, qrs_inds=indices, qrs_indices=indices, fs=60)
    assert "qrs_indices" in inspect.signature(processing.compute_hr).parameters
    assert "qrs_inds" not in inspect.signature(processing.compute_hr).parameters
