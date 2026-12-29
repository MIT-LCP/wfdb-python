"""Tests for delineating the P, QRS and T waves of an ECG."""

import numpy as np
import pytest

import wfdb
from wfdb import processing

RR_S = 0.8
# Peak times (s, relative to the R wave), widths (s) and amplitudes of the
# synthetic waves
P = (-0.16, 0.025, 0.15)
Q = (-0.02, 0.008, -0.1)
R = (0.0, 0.01, 1.0)
S = (0.022, 0.008, -0.2)
T = (0.3, 0.045, 0.3)


def make_ecg(fs, n_beats=20, t_sign=1, p_amplitude=P[2], seed=0):
    """Return a synthetic ECG and the sample indices of its R waves."""
    n = int((n_beats + 1) * RR_S * fs)
    t = np.arange(n) / fs
    ecg = np.random.default_rng(seed).normal(0, 0.005, n)
    beats = np.arange(1, n_beats + 1) * RR_S
    waves = [(P[0], P[1], p_amplitude), Q, R, S, (T[0], T[1], t_sign * T[2])]
    for beat in beats:
        for offset, width, amplitude in waves:
            ecg += amplitude * np.exp(-0.5 * ((t - beat - offset) / width) ** 2)
    return ecg, np.round(beats * fs).astype(int)


def waves_by_beat(ann, beats, fs):
    """Group the delineation of each beat, keyed by symbol and wave."""
    out = []
    names = {0: "P", 1: "QRS", 2: "T"}
    for beat in beats:
        lo, hi = beat - 0.3 * fs, beat + 0.5 * fs
        marks = {}
        for sample, symbol, num in zip(ann.sample, ann.symbol, ann.num):
            if not lo <= sample < hi:
                continue
            if symbol in "()":
                key = ("on" if symbol == "(" else "end", names[num])
            else:
                key = ("peak", {"p": "P", "N": "QRS", "t": "T"}[symbol])
            marks.setdefault(key, []).append(sample)
        out.append(marks)
    return out


@pytest.mark.parametrize(
    "fs",
    [250, 250.0, np.float32(250.0), np.float16(250.0), np.int64(250)],
    ids=["int", "float", "float32", "float16", "int64"],
)
def test_fs_type_does_not_change_the_annotations(fs):
    ecg, beats = make_ecg(250)
    expected = processing.delineate(ecg, 250, beats)
    ann = processing.delineate(ecg, fs, beats)
    assert np.array_equal(ann.sample, expected.sample)
    assert np.array_equal(ann.symbol, expected.symbol)
    assert np.array_equal(ann.num, expected.num)


@pytest.mark.parametrize("fs", [250, 360, 500])
def test_synthetic_waves_are_found(fs):
    ecg, beats = make_ecg(fs)
    ann = processing.delineate(ecg, fs, beats)
    tol = 0.012 * fs
    # Skip the first and last beats, whose neighbours are missing
    for marks in waves_by_beat(ann, beats, fs)[1:-1]:
        r = marks[("peak", "QRS")][0]
        assert abs(marks[("peak", "P")][0] - (r + P[0] * fs)) <= tol
        assert abs(marks[("peak", "T")][0] - (r + T[0] * fs)) <= tol
        for wave in ("P", "QRS", "T"):
            on, end = marks[("on", wave)][0], marks[("end", wave)][0]
            peak = marks[("peak", wave)][0]
            assert on < peak < end
        # The boundaries are in order and the QRS is of a normal width
        assert marks[("end", "P")][0] <= marks[("on", "QRS")][0]
        assert marks[("end", "QRS")][0] <= marks[("on", "T")][0]
        assert 0.04 * fs <= marks[("end", "QRS")][0] - marks[("on", "QRS")][0]
        assert marks[("end", "QRS")][0] - marks[("on", "QRS")][0] <= 0.12 * fs


def test_results_agree_across_sampling_frequencies():
    """The same ECG at 250 Hz and 500 Hz gives the same boundaries."""
    ecg250, beats250 = make_ecg(250)
    ecg500, beats500 = make_ecg(500)
    a = processing.delineate(ecg250, 250, beats250)
    b = processing.delineate(ecg500, 500, beats500)
    assert a.symbol == b.symbol
    np.testing.assert_allclose(a.sample / 250, b.sample / 500, atol=0.009)


@pytest.mark.parametrize("fs", [250, 360, 500])
@pytest.mark.parametrize("offset", [-5, 5, 100])
def test_offset_does_not_change_the_annotations(fs, offset):
    ecg, beats = make_ecg(fs)
    # Start in the first P wave and end in the last T wave
    start, stop = beats[0] - int(0.15 * fs), beats[-1] + int(0.32 * fs)
    ecg, beats = ecg[start:stop], beats - start
    expected = processing.delineate(ecg, fs, beats)
    ann = processing.delineate(ecg + offset, fs, beats)
    assert ann.symbol == expected.symbol
    np.testing.assert_array_equal(ann.sample, expected.sample)
    np.testing.assert_array_equal(ann.num, expected.num)


def test_inverted_t_wave():
    ecg, beats = make_ecg(250, t_sign=-1)
    ann = processing.delineate(ecg, 250, beats)
    t_nums = [n for s, n in zip(ann.symbol, ann.num) if s == "t"]
    assert len(t_nums) >= len(beats) - 2
    assert set(t_nums) == {1}


def test_upright_t_wave_num():
    ecg, beats = make_ecg(250)
    ann = processing.delineate(ecg, 250, beats)
    assert {n for s, n in zip(ann.symbol, ann.num) if s == "t"} == {0}


def test_missing_p_waves_are_left_out():
    ecg, beats = make_ecg(250, p_amplitude=0)
    ann = processing.delineate(ecg, 250, beats)
    assert ann.symbol.count("p") <= 2
    assert ann.symbol.count("N") == len(beats)


def test_qrs_location_need_not_be_exact():
    ecg, beats = make_ecg(250)
    exact = processing.delineate(ecg, 250, beats)
    shifted = processing.delineate(ecg, 250, beats + 8)
    assert exact.symbol == shifted.symbol
    np.testing.assert_array_equal(exact.sample, shifted.sample)


def test_near_duplicate_detections_count_once():
    ecg, beats = make_ecg(250)
    expected = processing.delineate(ecg, 250, beats)
    # Up to 60 ms away, the extra detection finds the same QRS peak. Further
    # away, it can find another peak of the same complex, whose boundaries
    # overlap those of the first.
    extras = (beats[5] + 5, beats[5] - 3, beats[0] + 2, beats[-1] + 4)
    extras += (beats[5] + 20, beats[5] - 20, beats[5] + 24)
    for extra in extras:
        qrs = np.sort(np.append(beats, extra))
        ann = processing.delineate(ecg, 250, qrs)
        assert ann.symbol.count("N") == len(beats)
        assert ann.symbol == expected.symbol
        np.testing.assert_array_equal(ann.sample, expected.sample)
        np.testing.assert_array_equal(ann.num, expected.num)


@pytest.mark.parametrize("fs", [250, 360, 500])
def test_qrs_complexes_do_not_overlap(fs):
    """An extra detection near a beat never gives overlapping complexes."""
    ecg, beats = make_ecg(fs)
    for offset in range(-int(0.15 * fs), int(0.15 * fs) + 1):
        for beat in (beats[0], beats[5], beats[-1]):
            ann = processing.delineate(
                ecg, fs, np.sort(np.append(beats, beat + offset))
            )
            qrs = [
                (sample, symbol)
                for sample, symbol, num in zip(ann.sample, ann.symbol, ann.num)
                if symbol in "()" and num == 1
            ]
            # Onsets and ends alternate, each complex ending before the next
            assert [symbol for _, symbol in qrs] == ["(", ")"] * (len(qrs) // 2)
            assert np.all(np.diff([sample for sample, _ in qrs]) > 0)
            assert len(qrs) == 2 * ann.symbol.count("N")


def test_annotation_fields():
    ecg, beats = make_ecg(250)
    ann = processing.delineate(ecg, 250, beats, record_name="rec", extension="ecg")
    assert ann.record_name == "rec"
    assert ann.extension == "ecg"
    assert ann.fs == 250
    assert np.all(np.diff(ann.sample) >= 0)
    assert set(ann.symbol) == {"(", ")", "p", "N", "t"}
    for symbol, num in zip(ann.symbol, ann.num):
        if symbol in "()":
            assert num in (0, 1, 2)


def test_annotation_can_be_written(tmp_path):
    ecg, beats = make_ecg(250)
    ann = processing.delineate(ecg, 250, beats, record_name="rec", extension="pu")
    wfdb.write_annotations(tmp_path / "rec.pu", ann)
    read = wfdb.read_annotations(tmp_path / "rec.pu")
    np.testing.assert_array_equal(read.sample, ann.sample)
    assert read.symbol == ann.symbol
    np.testing.assert_array_equal(read.num, ann.num)


def test_no_beats_gives_empty_annotation():
    ecg, _ = make_ecg(250)
    ann = processing.delineate(ecg, 250, [])
    assert len(ann.sample) == 0


def test_empty_signal_gives_empty_annotation():
    for qrs in ([], [0], [5]):
        ann = processing.delineate(np.array([]), 250, qrs)
        assert len(ann.sample) == 0
        assert ann.symbol == []
    ann = processing.delineate(np.array([]), 360, [])
    assert len(ann.sample) == 0


@pytest.mark.parametrize("fs", [250, 360, 500])
@pytest.mark.parametrize("offset", [0, 1, -5])
def test_gap_between_waves_does_not_move_them(fs, offset):
    """A gap where the ECG is flat gives the same waves, at any baseline."""
    ecg, beats = make_ecg(fs)
    expected = processing.delineate(ecg, fs, beats)
    sig = ecg + offset
    # Between the QRS complex and the T wave
    start = beats[10] + int(0.12 * fs)
    sig[start : start + int(0.05 * fs)] = np.nan
    given = sig.copy()
    ann = processing.delineate(sig, fs, beats)
    assert ann.symbol == expected.symbol
    np.testing.assert_allclose(ann.sample, expected.sample, atol=0.012 * fs)
    np.testing.assert_array_equal(sig, given)


@pytest.mark.parametrize("fs", [250, 360, 500])
@pytest.mark.parametrize("offset", [0, 1, -5])
def test_wave_in_a_gap_is_left_out(fs, offset):
    """No wave is marked where there is no signal."""
    ecg, beats = make_ecg(fs)
    expected = waves_by_beat(processing.delineate(ecg, fs, beats), beats, fs)
    sig = ecg + offset
    # The whole T wave
    start, stop = beats[10] + int(0.15 * fs), beats[10] + int(0.45 * fs)
    sig[start:stop] = np.nan
    ann = processing.delineate(sig, fs, beats)
    assert not np.any((ann.sample >= start) & (ann.sample < stop))
    waves = waves_by_beat(ann, beats, fs)
    assert ("peak", "T") not in waves[10]
    assert ("peak", "QRS") in waves[10]
    for i in (8, 9, 12, 13):
        assert waves[i] == expected[i]


@pytest.mark.parametrize("fs", [250, 360])
def test_all_samples_missing_gives_empty_annotation(fs):
    ann = processing.delineate(np.full(10 * fs, np.nan), fs, [fs, 2 * fs])
    assert len(ann.sample) == 0


def test_beats_at_the_edges_and_out_of_range():
    ecg, beats = make_ecg(250)
    qrs = np.concatenate([[-5, 0, 3], beats, [len(ecg) - 1, len(ecg) + 10]])
    ann = processing.delineate(ecg, 250, qrs)
    assert np.all((ann.sample >= 0) & (ann.sample < len(ecg)))


def test_record_100():
    """Every reference beat of MIT-BIH record 100 is delineated."""
    record = wfdb.read_record(
        "sample-data/100",
        kind="physical",
        layout="uniform",
        channels=[0],
        stop=21600,
    )
    ref = wfdb.read_annotations("sample-data/100.atr", stop=21600)
    beats = ref.sample[np.isin(ref.symbol, ["N", "V", "A"])]
    sig, fs = record.signals.values[:, 0], record.metadata.fs
    ann = processing.delineate(sig, fs, beats)
    peaks = ann.sample[np.array(ann.symbol) == "N"]
    assert len(peaks) == len(beats)
    assert np.max(np.abs(peaks - beats)) <= 0.05 * fs
    # Most beats in this record have a P and a T wave
    assert ann.symbol.count("p") >= 0.9 * len(beats)
    assert ann.symbol.count("t") >= 0.9 * len(beats)


def test_invalid_input():
    with pytest.raises(ValueError):
        processing.delineate(np.zeros((10, 2)), 250, [5])
    with pytest.raises(ValueError):
        processing.delineate(np.zeros(10), 0, [5])
