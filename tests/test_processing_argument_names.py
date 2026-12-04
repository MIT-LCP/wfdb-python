"""Readable processing keywords alongside established positional calls."""

import copy
import inspect
import pickle

import numpy as np
import pytest

import wfdb
from tests._legacy_reader import read_mutable_record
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


@pytest.mark.parametrize("function", [processing.correct_peaks, shift_peaks])
def test_peak_indices_keyword_matches_peak_inds(function):
    signal = np.array([0.0, 1.0, 2.0, 1.0, 0.0])
    kwargs = {"search_radius": 1}
    if function is processing.correct_peaks:
        kwargs.update(smooth_window_size=3, peak_dir="up")
    else:
        kwargs["peak_up"] = True
    indices = np.array([2])

    np.testing.assert_array_equal(
        function(signal=signal, peak_indices=indices, **kwargs),
        function(sig=signal, peak_inds=indices, **kwargs),
    )
    with pytest.raises(TypeError, match="both peak_inds and peak_indices"):
        function(signal=signal, peak_inds=indices, peak_indices=indices, **kwargs)
    assert "peak_indices" in inspect.signature(function).parameters
    assert "peak_inds" not in inspect.signature(function).parameters


def test_positional_signal_and_signal_keyword_conflict_names_both_spellings():
    signal = np.array([0.0, 1.0, 0.0])
    with pytest.raises(TypeError, match="both sig and signal"):
        processing.find_local_peaks(signal, radius=1, signal=signal)


def test_qrs_detectors_accept_signal_keyword():
    signal = read_mutable_record(
        "sample-data/100", layout="uniform", stop=4000, channels=[0]
    ).p_signal[:, 0]
    xqrs = processing.XQRS(signal=signal, fs=360)
    legacy = processing.XQRS(sig=signal, fs=360)
    assert xqrs.sig is legacy.sig is signal
    assert xqrs.signal is xqrs.sig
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


def test_gqrs_accepts_digital_signal_keyword():
    record = read_mutable_record(
        "sample-data/100", layout="uniform", stop=4000, channels=[0], kind="digital"
    )
    kwargs = {
        "fs": record.fs,
        "adc_gain": record.adc_gain[0],
        "adc_zero": record.adc_zero[0],
    }
    digital = record.d_signal[:, 0]
    np.testing.assert_array_equal(
        processing.gqrs_detect(digital_signal=digital, **kwargs),
        processing.gqrs_detect(d_sig=digital, **kwargs),
    )
    with pytest.raises(TypeError, match="both d_sig and digital_signal"):
        processing.gqrs_detect(d_sig=digital, digital_signal=digital, **kwargs)
    assert "digital_signal" in inspect.signature(processing.gqrs_detect).parameters


def test_xqrs_qrs_indices_shares_legacy_array_after_detection():
    signal = read_mutable_record(
        "sample-data/100", layout="uniform", stop=4000, channels=[0]
    ).p_signal[:, 0]
    detector = processing.XQRS(signal=signal, fs=360)
    detector.detect(verbose=False)
    assert detector.qrs_indices is detector.qrs_inds
    assert detector.signal is detector.sig is signal
    assert "qrs_indices" not in vars(detector)
    assert "signal" not in vars(detector)

    for saved in (copy.copy(detector), pickle.loads(pickle.dumps(detector))):
        assert saved.qrs_indices is saved.qrs_inds
        assert saved.signal is saved.sig

    replacement = np.array([100, 200])
    detector.qrs_indices = replacement
    assert detector.qrs_inds is replacement
    detector.qrs_inds = np.array([300])
    assert detector.qrs_indices.tolist() == [300]
    detector.signal = signal.copy()
    assert detector.sig is detector.signal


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


def test_compute_hr_n_samples_and_calc_rr_qrs_locations():
    indices = np.array([0, 2, 6, 12])
    np.testing.assert_array_equal(
        processing.compute_hr(n_samples=14, qrs_indices=indices, fs=60),
        processing.compute_hr(sig_len=14, qrs_inds=indices, fs=60),
    )
    with pytest.raises(TypeError, match="both sig_len and n_samples"):
        processing.compute_hr(sig_len=14, n_samples=14, qrs_indices=indices, fs=60)
    assert "n_samples" in inspect.signature(processing.compute_hr).parameters

    np.testing.assert_array_equal(
        processing.calc_rr(qrs_locations=indices),
        processing.calc_rr(qrs_locs=indices),
    )
    with pytest.raises(TypeError, match="both qrs_locs and qrs_locations"):
        processing.calc_rr(qrs_locs=indices, qrs_locations=indices)
    assert "qrs_locations" in inspect.signature(processing.calc_rr).parameters
    np.testing.assert_allclose(
        processing.calc_rr(
            qrs_locations=np.array([0.0, 0.5, 1.2]),
            qrs_units="seconds",
            rr_units="seconds",
        ),
        [0.5, 0.7],
    )


def test_bxb_n_frames_matches_legacy_sig_len():
    annotation = wfdb.read_annotations("sample-data/100.atr", stop=1000)
    old = processing.bxb(annotation, annotation, sig_len=1000, start=0)
    new = processing.bxb(annotation, annotation, n_frames=1000, start=0)
    assert old.count("N", "n") == new.count("N", "n")
    with pytest.raises(TypeError, match="both sig_len and n_frames"):
        processing.bxb(annotation, annotation, sig_len=1000, n_frames=1000)
    assert "n_frames" in inspect.signature(processing.bxb).parameters
