"""Tests of the delay between the beats of two signals."""

import datetime

import numpy as np
import pytest

import wfdb
from wfdb import processing

FS = 250


def _beats(n=1450, variation=0.05, seed=0):
    """Return beats about 0.8 s apart, with the given variation in seconds."""
    rng = np.random.default_rng(seed)
    intervals = rng.normal(0.8, variation, n)
    return np.round(np.cumsum(intervals) * FS).astype(int)


@pytest.mark.parametrize("delay", [0.0, 0.3, -4.2, 7.6])
def test_delays_shorter_and_longer_than_a_beat(delay):
    beats = _beats()
    result = processing.signal_delay(beats, beats + round(delay * FS), FS)
    # A shift to before sample 0 adds a window there with too few beats
    found = ~np.isnan(result.delays)
    assert result.times[found].tolist() == [0, 300, 600, 900]
    np.testing.assert_allclose(result.delays[found], delay, atol=1 / FS)
    np.testing.assert_allclose(result.spreads[found], 0, atol=1 / FS)
    assert result.n_beats.sum() > 1350


def test_missed_extra_and_jittered_beats():
    rng = np.random.default_rng(1)
    beats = _beats()
    pulses = beats + round(0.25 * FS) + rng.integers(-3, 4, beats.size)
    pulses = np.concatenate(
        [pulses[rng.random(pulses.size) > 0.2], rng.integers(0, pulses[-1], 100)]
    )
    result = processing.signal_delay(beats, pulses, FS)
    np.testing.assert_allclose(result.delays, 0.25, atol=0.02)
    assert np.all(result.spreads < 0.04)


def test_a_shift_partway_through_shows():
    beats = _beats()
    pulses = beats + round(0.2 * FS)
    pulses[pulses > 600 * FS] += 2 * FS
    result = processing.signal_delay(beats, pulses, FS)
    np.testing.assert_allclose(result.delays, [0.2, 0.2, 2.2, 2.2], atol=0.01)


@pytest.mark.parametrize("shift", [0.0, 3.0, -7.5])
def test_recorded_ecg_and_blood_pressure(shift):
    # Beats found by WFDB's wqrs in the ECG and by wabp in the blood pressure
    ecg = wfdb.read_annotations("sample-data/12726.wqrs").sample
    abp = wfdb.read_annotations("sample-data/12726.wabp").sample

    result = processing.signal_delay(ecg, abp + round(shift * 250), 250, window=None)

    np.testing.assert_allclose(result.delays, 0.22 + shift)
    assert result.n_beats[0] > 0.98 * len(ecg)


@pytest.mark.parametrize("offset", [0, 3, 12345678])
@pytest.mark.parametrize(
    ("samples", "delay_range"),
    [(20, (0.2, 0.6)), (29, (0.0, 0.29)), (57, (0.57, 1.0))],
)
def test_a_delay_on_the_limit_of_the_range(offset, samples, delay_range):
    # None of these limits, or the beat times in seconds, is exact in binary
    beats = np.arange(10) * 100 + offset

    result = processing.signal_delay(
        beats, beats + samples, fs=100, delay_range=delay_range, tolerance=0.01
    )

    assert result.n_beats.sum() == 10
    np.testing.assert_allclose(result.delays[~np.isnan(result.delays)], samples / 100)


@pytest.mark.parametrize("delay_range", [(0.0, 0.6), (0.6, 1.2), (0.0, 1.2)])
def test_scattered_delays_around_a_limit_of_the_range(delay_range):
    # Cutting the range off at 0.6 s used to give the median of half the beats
    rng = np.random.default_rng(0)
    beats = np.cumsum(rng.integers(70, 110, 1000))
    pulses = beats + 60 + rng.integers(-4, 5, beats.size)

    result = processing.signal_delay(
        beats, pulses, fs=100, window=None, delay_range=delay_range
    )

    assert result.delays.tolist() == [0.6]
    assert result.n_beats.tolist() == [1000]


@pytest.mark.parametrize("delay_range", [(0.0, 0.58), (0.62, 1.2)])
def test_a_delay_just_outside_the_range(delay_range):
    rng = np.random.default_rng(0)
    beats = np.cumsum(rng.integers(70, 110, 1000))
    pulses = beats + 60 + rng.integers(-4, 5, beats.size)

    result = processing.signal_delay(
        beats, pulses, fs=100, window=None, delay_range=delay_range
    )

    assert np.isnan(result.delays).all()


def test_no_beat_is_counted_twice():
    beats = _beats(n=100)
    # A tolerance that reaches the next beat
    wide = processing.signal_delay(beats, beats + 50, FS, window=None, tolerance=0.5)
    assert wide.n_beats[0] <= 100
    # Each reference beat listed twice
    twice = processing.signal_delay(
        np.repeat(beats[:6], 2), beats[:6] + 50, FS, window=None
    )
    assert np.isnan(twice.delays).all()


@pytest.mark.parametrize("n", [2, 10, 11])
def test_a_few_beats_of_a_regular_rhythm_do_not_show_a_delay(n):
    beats = np.arange(1, n + 1) * 200

    result = processing.signal_delay(beats, beats + 50, FS, window=None, min_beats=2)

    assert np.isnan(result.delays).all()


def test_beats_before_sample_zero_are_not_dropped():
    beats = _beats()
    pulses = beats + 25 - 600 * FS

    result = processing.signal_delay(beats, pulses, FS, delay_range=(-601, 0))

    assert result.times[0] == -600
    np.testing.assert_allclose(result.delays[~np.isnan(result.delays)], -599.9)
    assert result.n_beats.sum() == beats.size


def test_window_as_a_timedelta():
    beats = _beats()
    by_seconds = processing.signal_delay(beats, beats + 25, FS, window=60)
    by_timedelta = processing.signal_delay(
        beats, beats + 25, FS, window=datetime.timedelta(minutes=1)
    )

    np.testing.assert_array_equal(by_timedelta.times, by_seconds.times)
    np.testing.assert_array_equal(by_timedelta.delays, by_seconds.delays)


@pytest.mark.parametrize(
    "window",
    [
        np.timedelta64(10, "s"),
        np.timedelta64(10_000_000_000, "ns"),
        np.timedelta64(400_000_000, "25ns"),
    ],
)
def test_numpy_window_preserves_a_change_in_delay(window):
    # One beat per second. The delay changes after the first ten seconds.
    beats = np.arange(30) * 100
    pulses = beats + np.where(beats < 1000, 10, 30)
    result = processing.signal_delay(
        beats, pulses, fs=100, window=window, delay_range=(0, 0.5)
    )

    np.testing.assert_array_equal(result.times, [0, 10, 20])
    np.testing.assert_array_equal(result.n_beats, [10, 10, 10])
    np.testing.assert_allclose(result.delays, [0.1, 0.3, 0.3])


def test_one_window_for_the_whole_record():
    beats = _beats()
    result = processing.signal_delay(beats, beats + 50, FS, window=None)
    assert result.times.tolist() == [0]
    np.testing.assert_allclose(result.delays, 0.2)


def test_a_regular_rhythm_does_not_show_a_delay_over_a_wide_range():
    beats = np.arange(1, 500) * 200
    pulses = beats + 50
    result = processing.signal_delay(beats, pulses, FS)
    assert np.all(np.isnan(result.delays))
    assert np.all(result.n_beats == 0)
    # A range shorter than a beat settles it
    result = processing.signal_delay(beats, pulses, FS, delay_range=(0, 0.6))
    np.testing.assert_allclose(result.delays, 0.2)


def test_a_fairly_regular_rhythm_needs_a_narrow_range():
    # Intervals that vary by 2%, as documented in the Notes
    beats = _beats(variation=0.016)
    pulses = beats + round(0.2 * FS)
    result = processing.signal_delay(beats, pulses, FS)
    assert np.all(np.isnan(result.delays))
    result = processing.signal_delay(beats, pulses, FS, delay_range=(0, 0.6))
    np.testing.assert_allclose(result.delays, 0.2)


def test_unrelated_beats_do_not_show_a_delay():
    result = processing.signal_delay(_beats(seed=2), _beats(seed=3), FS)
    assert np.all(np.isnan(result.delays))


def test_windows_without_enough_beats():
    beats = _beats(n=8)
    result = processing.signal_delay(beats, beats + 10, FS)
    assert np.isnan(result.delays).all()
    assert processing.signal_delay(beats, [], FS).delays.size == 0
    assert np.isnan(processing.signal_delay([], beats, FS).delays).all()


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        ({"fs": 0}, "fs"),
        ({"fs": np.inf}, "fs"),
        ({"fs": True}, "fs"),
        ({"window": 0}, "window"),
        ({"window": np.inf}, "window"),
        ({"window": np.timedelta64(0, "s")}, "window"),
        ({"window": np.timedelta64(-1, "ns")}, "window"),
        ({"window": np.timedelta64("NaT", "ns")}, "window"),
        ({"window": np.timedelta64(1, "M")}, "window"),
        ({"window": np.timedelta64(1, "Y")}, "window"),
        ({"delay_range": (1, -1)}, "delay_range"),
        ({"delay_range": (-np.inf, 1)}, "delay_range"),
        ({"tolerance": 0}, "tolerance"),
        ({"tolerance": np.inf}, "tolerance"),
        ({"min_beats": 0}, "min_beats"),
        ({"reference_indices": [[1, 2]]}, "reference_indices"),
        ({"other_indices": [1, np.nan]}, "other_indices"),
    ],
)
def test_invalid_arguments(arguments, message):
    kwargs = {"reference_indices": [1, 2], "other_indices": [2, 3], "fs": FS}
    kwargs.update(arguments)
    with pytest.raises(ValueError, match=message):
        processing.signal_delay(**kwargs)


def test_beats_at_window_edges_with_a_gap():
    pulses = np.array([-100, -50, 0, 50, 200, 250])
    result = processing.signal_delay(
        pulses - 10, pulses, fs=100, window=1, delay_range=(0, 0.2), min_beats=2
    )

    np.testing.assert_array_equal(result.times, [-1, 0, 1, 2])
    np.testing.assert_array_equal(result.n_beats, [2, 2, 0, 2])
    np.testing.assert_allclose(result.delays, [0.1, 0.1, np.nan, 0.1])


def test_beats_with_different_numbers_of_candidates():
    # The pulse at 100 has two candidates, the one at 170 has none,
    # and each remaining pulse has one.
    result = processing.signal_delay(
        [0, 80, 95, 200, 400],
        [20, 100, 170, 220, 420],
        fs=100,
        delay_range=(0, 0.3),
        tolerance=0.01,
        min_beats=4,
    )

    np.testing.assert_array_equal(result.n_beats, [4])
    np.testing.assert_allclose(result.delays, [0.2])
    np.testing.assert_array_equal(result.spreads, [0])


def test_reasons_say_why_no_delay_is_reported():
    beats = _beats()
    # A known delay is found, so there is no reason to report
    found = processing.signal_delay(beats, beats + 62, FS, window=None)
    np.testing.assert_allclose(found.delays, 62 / FS)
    assert found.reasons.tolist() == [""]

    # A regular rhythm fits several delays over a wide range, and narrowing
    # the range to where the delay is known to lie settles it
    regular = np.arange(1, 500) * 200
    ambiguous = processing.signal_delay(regular, regular + 50, FS)
    assert np.all(np.isnan(ambiguous.delays))
    assert set(ambiguous.reasons.tolist()) == {"ambiguous"}
    settled = processing.signal_delay(regular, regular + 50, FS, delay_range=(0, 0.6))
    np.testing.assert_allclose(settled.delays, 0.2)
    assert set(settled.reasons.tolist()) == {""}

    # The delay that fits best is outside the range that was searched
    outside = processing.signal_delay(
        beats, beats + 62, FS, window=None, delay_range=(0, 0.2)
    )
    assert np.isnan(outside.delays).all()
    assert outside.reasons.tolist() == ["outside_range"]

    # Unrelated beats match too seldom for a delay to be reported
    unrelated = processing.signal_delay(_beats(seed=2), _beats(seed=3), FS)
    assert np.all(np.isnan(unrelated.delays))
    assert set(unrelated.reasons.tolist()) == {"too_few_matched"}

    # Too few beats in the window, and no reference beats at all
    few = processing.signal_delay(beats[:8], beats[:8] + 10, FS)
    assert few.reasons.tolist() == ["too_few_beats"]
    none = processing.signal_delay([], beats, FS)
    assert set(none.reasons.tolist()) == {"too_few_beats"}
    assert processing.signal_delay(beats, [], FS).reasons.size == 0


def test_every_beat_before_the_first_sample():
    beats = np.arange(-50_000, -41_000, 90)
    result = processing.signal_delay(beats, beats + 25, 100, delay_range=(0, 0.5))
    assert result.times.tolist() == [-600]
    assert result.delays.tolist() == [0.25]


@pytest.fixture(scope="module")
def tilt_record():
    """An ECG and a blood pressure recorded by the same device."""
    return wfdb.read_record("sample-data/12726", layout="uniform")


def _with_pressure(record, change):
    """Return the record with its blood pressure changed by a function."""
    values = record.signals.values.copy()
    values[:, 0] = change(values[:, 0])
    return record.with_values(values)


def test_record_delay_in_each_window(tilt_record):
    result = processing.signal_delay_record(
        tilt_record, "ECG", "ABP", delay_range=(-0.5, 0.5)
    )
    assert result.times.tolist() == [300.0 * number for number in range(11)]
    # In one window the detector finds two onsets in each pulse
    found = ~np.isnan(result.delays)
    assert result.reasons[~found].tolist() == ["too_few_matched"]
    np.testing.assert_allclose(result.delays[found], 0.2, atol=0.02)


@pytest.mark.parametrize("seconds", [3, -7])
def test_record_shift_is_measured(tilt_record, seconds):
    def delay(record):
        found = processing.signal_delay_record(record, "ECG", "ABP", window=None)
        return found.delays[0]

    shifted = _with_pressure(tilt_record, lambda values: np.roll(values, seconds * 250))
    np.testing.assert_allclose(delay(shifted) - delay(tilt_record), seconds, atol=0.01)


def test_record_beats_from_annotations(tilt_record):
    ecg = wfdb.read_annotations("sample-data/12726.wqrs")
    abp = wfdb.read_annotations("sample-data/12726.wabp")
    # The calibration pulses that wabp marks are not beats
    beats = [
        found.sample_indices[np.array(found.symbols) != "CAL"] for found in (ecg, abp)
    ]
    expected = processing.signal_delay(*beats, 250, window=None)
    result = processing.signal_delay_record(tilt_record, ecg, abp, window=None)
    assert result.delays == expected.delays
    assert result.n_beats == expected.n_beats

    # Sample numbers at another frequency are converted to the record's
    ecg.sample_indices, ecg.fs = ecg.sample_indices * 2, 500
    result = processing.signal_delay_record(tilt_record, ecg, abp, window=None)
    assert result.delays == expected.delays


def test_record_with_a_numpy_window(tilt_record):
    ecg = wfdb.read_annotations("sample-data/12726.wqrs")
    abp = wfdb.read_annotations("sample-data/12726.wabp")
    result = processing.signal_delay_record(
        tilt_record, ecg, abp, window=np.timedelta64(600_000_000_000, "ns")
    )
    assert result.times.tolist() == [0, 600, 1200, 1800, 2400, 3000]


def test_record_ignores_annotations_outside_it():
    record = wfdb.read_record("sample-data/12726", layout="uniform", stop=150_000)
    abp = wfdb.read_annotations("sample-data/12726.wabp")
    abp.sample_indices[0] = -5_000_000
    result = processing.signal_delay_record(record, "ECG", abp, delay_range=(-0.5, 0.5))
    assert result.times.tolist() == [0, 300]
    np.testing.assert_allclose(result.delays, 0.19, atol=0.02)


def test_record_window_that_starts_inside_the_last_frame(tmp_path):
    # The second window starts at frame 187.5 of 188
    path = tmp_path / "record"
    wfdb.write_signals(
        path,
        [np.zeros(752)],
        fs=62.5,
        samples_per_frame=[4],
        kind="physical",
        formats=["16"],
        channel_names=["ECG"],
        units=["mV"],
    )
    record = wfdb.read_record(path, layout="expanded")
    indices = np.array([250, 500, 751])
    beats = wfdb.Annotation(
        "record", "atr", sample_indices=indices, symbols=["N"] * 3, fs=250
    )
    result = processing.signal_delay_record(
        record, beats, beats, window=3, min_beats=1, delay_range=(-0.1, 0.1)
    )
    assert result.times.tolist() == [0, 3]
    assert result.n_beats.tolist() == [2, 1]


@pytest.mark.parametrize("layout", ["uniform", "expanded"])
@pytest.mark.parametrize("kind", ["physical", "digital"])
@pytest.mark.parametrize(("pulse", "delay"), [("ABP", 0.192), ("PLETH", 0.264)])
def test_record_layouts_and_pulse_signals(layout, kind, pulse, delay):
    # The ECG has four samples per frame, and the plethysmogram is not in mmHg
    record = wfdb.read_record(
        "sample-data/multi-segment/041s/041s", layout=layout, kind=kind
    )
    result = processing.signal_delay_record(record, "III", pulse, delay_range=(0, 0.6))
    np.testing.assert_allclose(result.delays, [delay], atol=0.02)


def test_record_signal_types(tilt_record):
    same = processing.signal_delay_record(
        tilt_record, "ABP", "ABP", reference_type="pulse", window=None
    )
    assert same.delays == 0
    same = processing.signal_delay_record(
        tilt_record, "ECG", "ECG", other_type="ecg", window=None
    )
    assert same.delays == 0


@pytest.mark.parametrize("value", [np.nan, 80.0])
def test_record_without_pulses_has_every_window(tilt_record, value):
    record = _with_pressure(tilt_record, lambda values: np.full_like(values, value))
    result = processing.signal_delay_record(record, "ECG", "ABP")
    assert result.times.size == 11
    assert set(result.reasons) == {"too_few_beats"}
    result = processing.signal_delay_record(record, "ECG", "ABP", window=None)
    assert result.reasons.tolist() == ["too_few_beats"]


def _write_ecg_and_pulse(path, values, units, fs=250):
    wfdb.write_signals(
        path,
        values,
        fs=fs,
        kind="physical",
        formats=["32", "32"],
        channel_names=["ECG", "pulse"],
        units=["mV", units],
    )
    return wfdb.read_record(path, layout="uniform")


@pytest.mark.parametrize(("units", "gain"), [("mmHg", 1.0), ("kPa", 0.133)])
@pytest.mark.parametrize("flat", [0.0, 0.95])
def test_record_pulse_units_do_not_matter(tmp_path, tilt_record, units, gain, flat):
    values = tilt_record.signals.values[:, [1, 0]] * [1, gain]
    # A long flat start must not hide the pulses after it
    values[: int(flat * len(values)), 1] = 0
    record = _write_ecg_and_pulse(tmp_path / "record", values, units)
    result = processing.signal_delay_record(
        record, "ECG", "pulse", delay_range=(-0.5, 0.5)
    )
    np.testing.assert_allclose(result.delays[-1], 0.192, atol=0.01)


def _spike(values):
    values[1_000:1_010] += 40_000


def _off_at_the_start(values):
    values[:60_000] = 0


def _off_at_the_end(values):
    values[-500:] = 0


def _mostly_off(values):
    noise = np.random.default_rng(0).normal(0, 0.05, 500_000)
    values[:500_000] = noise


def _missing_samples(values):
    values[::3] = np.nan


def _dropouts(values):
    values[::1750] = 0


@pytest.mark.parametrize(
    "artifact",
    [
        _spike,
        _off_at_the_start,
        _off_at_the_end,
        _mostly_off,
        _missing_samples,
        _dropouts,
    ],
)
@pytest.mark.parametrize(
    ("units", "gain", "level"), [("mmHg", 1, 0), ("NU", 0.3, 20_000)]
)
def test_record_sensor_artifacts(tmp_path, tilt_record, artifact, units, gain, level):
    # A raw plethysmogram has small pulses on a high level
    values = tilt_record.signals.values[:, [1, 0]] * [1, gain] + [0, level]
    artifact(values[:, 1])
    record = _write_ecg_and_pulse(tmp_path / "record", values, units)
    result = processing.signal_delay_record(
        record, "ECG", "pulse", delay_range=(-0.5, 0.5)
    )
    lost = 7 if artifact is _mostly_off else 1
    assert np.isnan(result.delays).sum() <= lost
    np.testing.assert_allclose(np.nanmedian(result.delays), 0.192, atol=0.01)


@pytest.mark.parametrize("layout", ["uniform", "expanded"])
def test_record_without_an_ecg(layout):
    record = wfdb.read_record(
        "sample-data/multi-segment/s00001/s00001-2896-10-09-01-56", layout=layout
    )
    result = processing.signal_delay_record(record, "II", "ABP", window=None)
    assert result.reasons.tolist() == ["too_few_beats"]


def test_record_and_annotations_from_a_later_start(tmp_path, tilt_record):
    # wqrs marks the start of each QRS complex, before xqrs does
    ecg = wfdb.read_annotations("sample-data/12726.wqrs")
    ecg.sample_indices, ecg.fs = ecg.sample_indices * 2, 500
    wfdb.write_annotations(tmp_path / "beats.qrs", ecg)
    record = wfdb.read_record("sample-data/12726", layout="uniform", start=75_000)
    ecg = wfdb.read_annotations(
        tmp_path / "beats.qrs", start=150_000, relative_samples=True
    )
    result = processing.signal_delay_record(record, ecg, "ABP", window=None)
    np.testing.assert_allclose(result.delays, 0.234, atol=0.01)


@pytest.mark.parametrize("fs", [50, 62.5, 100, 125, 360, 500])
def test_record_sampling_frequencies(tmp_path, tilt_record, fs):
    times = np.arange(600 * fs) / fs
    values = tilt_record.signals.values[:160_000, [1, 0]]
    values = [np.interp(times, np.arange(160_000) / 250, v) for v in values.T]
    path = tmp_path / "record"
    record = _write_ecg_and_pulse(path, np.transpose(values), "mmHg", fs)
    result = processing.signal_delay_record(
        record, "ECG", "pulse", delay_range=(-0.5, 0.5)
    )
    np.testing.assert_allclose(result.delays, [0.19, 0.208], atol=0.01)


def test_record_pulses_that_stop_early(tilt_record):
    def stop(values):
        values[250_000:] = np.nan
        return values

    record = _with_pressure(tilt_record, stop)
    result = processing.signal_delay_record(
        record, "ECG", "ABP", delay_range=(-0.5, 0.5)
    )
    assert result.times.size == 11
    assert not np.isnan(result.delays[:3]).any()
    assert set(result.reasons[4:]) == {"too_few_beats"}


def test_record_invalid_arguments(tilt_record):
    with pytest.raises(TypeError, match="record must be a RecordData"):
        processing.signal_delay_record(np.zeros(10), "ECG", "ABP")
    with pytest.raises(ValueError, match="no signal 'II', only ABP, ECG, Angle"):
        processing.signal_delay_record(tilt_record, "II", "ABP")
    with pytest.raises(TypeError, match="other must be the name of a signal"):
        processing.signal_delay_record(tilt_record, "ECG", 0)
    with pytest.raises(ValueError, match="other_type must be 'ecg' or 'pulse'"):
        processing.signal_delay_record(tilt_record, "ECG", "ABP", other_type="abp")
