"""Tests for wfdb.processing.average_beats."""

import numpy as np
import pytest

import wfdb
from wfdb.processing import average_beats


def _record(tmp_path, signals, *, fs=100, samples_per_frame=None, **kwargs):
    """Write signals with a gain of 1 and read them back as a RecordData."""
    n_sig = len(signals)
    signals = [np.ma.asarray(signal, dtype=np.int64) for signal in signals]
    wfdb.write_signals(
        tmp_path / "rec",
        signals if samples_per_frame else np.ma.column_stack(signals),
        fs=fs,
        kind="digital",
        formats="16",
        channel_names=[f"s{i}" for i in range(n_sig)],
        units=["mV"] * n_sig,
        samples_per_frame=samples_per_frame,
        adc_gain=[1.0] * n_sig,
        baseline=[0] * n_sig,
    )
    layout = "expanded" if samples_per_frame else "uniform"
    return wfdb.read_record(tmp_path / "rec", layout=layout, **kwargs)


def _annotations(samples, symbols=None, **kwargs):
    return wfdb.Annotation(
        "rec",
        "atr",
        np.array(samples, dtype=np.int64),
        symbol=symbols or ["N"] * len(samples),
        **kwargs,
    )


def test_matches_a_direct_average():
    record = wfdb.read_record("sample-data/100", layout="uniform")
    annotations = wfdb.read_annotations(
        "sample-data/100.atr", label_fields=["symbol", "label_store"]
    )
    result = average_beats(record, annotations)

    is_beat = np.isin(annotations.symbol, ["N", "A", "V"])
    assert set(np.array(annotations.symbol)[~is_beat]) == {"+"}
    padded = np.pad(record.signals.values, ((18, 18), (0, 0)), constant_values=np.nan)
    windows = np.array([padded[s : s + 37] for s in annotations.sample[is_beat]])
    assert list(result) == ["MLII", "V5"]
    for channel, beat in enumerate(result.values()):
        np.testing.assert_allclose(beat.times * 360, np.arange(-18, 19), atol=1e-9)
        np.testing.assert_allclose(
            beat.average, np.nanmean(windows, axis=0)[:, channel]
        )
        np.testing.assert_array_equal(
            beat.n_beats, np.isfinite(windows[:, :, channel]).sum(axis=0)
        )
        assert beat.units == "mV"


@pytest.mark.parametrize(
    ("fs", "start", "stop", "first", "last"),
    [
        (360, -0.05, 0.05, -18, 18),
        (250, -0.05, 0.05, -13, 13),
        (100, -0.025, 0.025, -3, 3),
        (100, 0.025, 0.035, 3, 4),
        (128, -0.25, 0.25, -32, 32),
        (360, -0.1, 0.2, -36, 72),
        (100, 0.02, 0.04, 2, 4),
        (100, 0, 0, 0, 0),
    ],
)
def test_window_includes_both_ends(tmp_path, fs, start, stop, first, last):
    record = _record(tmp_path, [np.arange(400)], fs=fs)
    beat = average_beats(record, _annotations([200]), start=start, stop=stop)["s0"]
    offsets = np.arange(first, last + 1)
    np.testing.assert_allclose(beat.times, offsets / fs)
    np.testing.assert_array_equal(beat.average, 200 + offsets)


def test_positions_outside_the_record_are_left_out(tmp_path):
    record = _record(tmp_path, [np.arange(1, 101)])
    annotations = _annotations([0, 50, 99, 500])
    beat = average_beats(record, annotations, start=-0.01, stop=0.01)["s0"]
    np.testing.assert_array_equal(beat.n_beats, [2, 3, 2])
    np.testing.assert_allclose(beat.average, [(50 + 99) / 2, 152 / 3, (2 + 52) / 2])


@pytest.mark.parametrize("kind", ["physical", "digital"])
def test_missing_samples_are_left_out_of_their_channel(tmp_path, kind):
    signal = np.arange(100)
    gap = np.ma.masked_where(np.isin(signal, [21, 40, 41, 61]), signal)
    record = _record(tmp_path, [signal, gap], kind=kind)
    result = average_beats(record, _annotations([20, 40, 60]), start=0, stop=0.01)
    np.testing.assert_array_equal(result["s0"].n_beats, [3, 3])
    np.testing.assert_array_equal(result["s0"].average, [40, 41])
    np.testing.assert_array_equal(result["s1"].n_beats, [2, 0])
    np.testing.assert_array_equal(result["s1"].average, [40, np.nan])


def test_channels_with_different_frequencies(tmp_path):
    # Annotations are at the frame rate, so 30 is sample 60 of the first channel
    record = _record(
        tmp_path, [np.arange(200), np.arange(100)], samples_per_frame=[2, 1]
    )
    result = average_beats(
        record, _annotations([30, 50], fs=100), start=-0.01, stop=0.01
    )
    np.testing.assert_allclose(result["s0"].times, [-0.01, -0.005, 0, 0.005, 0.01])
    np.testing.assert_array_equal(result["s0"].average, [78, 79, 80, 81, 82])
    np.testing.assert_allclose(result["s1"].times, [-0.01, 0, 0.01])
    np.testing.assert_array_equal(result["s1"].average, [39, 40, 41])


@pytest.mark.parametrize("samples_per_frame", [None, [2]])
def test_annotations_with_their_own_frequency(tmp_path, samples_per_frame):
    spf = samples_per_frame[0] if samples_per_frame else 1
    record = _record(tmp_path, [np.arange(200)], samples_per_frame=samples_per_frame)
    # Sample 400 at 1000 Hz is 0.4 s
    annotations = _annotations([400], fs=1000)
    beat = average_beats(record, annotations, start=0, stop=0)["s0"]
    assert beat.average == [40 * spf]


def test_annotation_halfway_between_samples(tmp_path):
    # Sample 90 at 1000 Hz is sample 31.5 at 350 Hz. Rounding up puts the
    # center just outside the record, but the preceding sample is still in it.
    record = _record(tmp_path, [np.arange(32)], fs=350)
    annotations = _annotations([90], fs=1000)
    beat = average_beats(record, annotations, start=-1 / 350, stop=0)["s0"]
    np.testing.assert_array_equal(beat.n_beats, [1, 0])
    np.testing.assert_array_equal(beat.average, [31, np.nan])


@pytest.mark.parametrize(
    ("labels", "expected"),
    [
        (None, 15),  # Only N and B are beats
        ("t", 40),
        (["N", "t"], 25),
        ({"N", "B", "t", ")"}, 37.5),
        ("V", np.nan),
        ([], np.nan),
    ],
)
@pytest.mark.parametrize("field", ["symbol", "label_store", "description"])
def test_labels(tmp_path, labels, expected, field):
    record = _record(tmp_path, [np.arange(100)])
    annotations = _annotations([10, 20, 40, 80], ["N", "B", "t", ")"])
    annotations.set_label_elements(field)
    beat = average_beats(record, annotations, start=0, stop=0, labels=labels)["s0"]
    np.testing.assert_array_equal(beat.average, [expected])


def test_custom_descriptions(tmp_path):
    record = _record(tmp_path, [np.arange(100)])
    # The unused description "Waveform onset" is also a standard label.
    custom = [(42, "x1", "Extra"), (43, "x2", "Waveform onset")]
    annotations = wfdb.Annotation(
        "rec",
        "atr",
        sample=np.array([10, 20, 40]),
        description=["Normal beat", "Extra", "Normal beat"],
        custom_labels=custom,
    )
    beats = average_beats(record, annotations, start=0, stop=0)["s0"]
    extra = average_beats(record, annotations, start=0, stop=0, labels="x1")["s0"]
    np.testing.assert_array_equal(beats.average, [25])
    np.testing.assert_array_equal(extra.average, [20])
    assert annotations.get_label_fields() == ["description"]
    assert annotations.custom_labels == custom


def test_no_annotations(tmp_path):
    record = _record(tmp_path, [np.arange(100)])
    beat = average_beats(record, _annotations([]), start=0, stop=0.01)["s0"]
    np.testing.assert_array_equal(beat.average, [np.nan, np.nan])
    np.testing.assert_array_equal(beat.n_beats, [0, 0])


def test_annotations_relative_to_a_later_start():
    path = "sample-data/100"
    whole = wfdb.read_record(path, layout="uniform")
    annotations = wfdb.read_annotations(f"{path}.atr", start=900, stop=5100)
    part = wfdb.read_record(path, start=900, stop=5100, layout="uniform")
    relative = wfdb.read_annotations(
        f"{path}.atr", start=900, stop=5100, relative_samples=True
    )
    expected = average_beats(whole, annotations)["V5"]
    np.testing.assert_allclose(
        average_beats(part, relative)["V5"].average, expected.average
    )


def test_repeated_channel_names(tmp_path):
    _record(tmp_path, [np.zeros(9), np.ones(9)])
    header = tmp_path / "rec.hea"
    header.write_text(header.read_text().replace("s1", "s0"))
    record = wfdb.read_record(tmp_path / "rec", layout="uniform")
    result = average_beats(record, _annotations([4]), start=0, stop=0)
    assert {name: beat.average[0] for name, beat in result.items()} == {
        "s0": 0,
        "s0_2": 1,
    }


def test_inputs_are_not_modified(tmp_path):
    record = _record(tmp_path, [np.arange(100)], kind="digital")
    annotations = _annotations([10, 20], ["N", "x1"])
    annotations.custom_labels = [(42, "x1", "Extra")]
    before = record.signals.values.copy()
    average_beats(record, annotations)
    average_beats(record, annotations, labels="x1")
    np.testing.assert_array_equal(record.signals.values, before)
    assert record.signals.kind == "digital"
    assert annotations.label_store is None
    assert annotations.custom_labels == [(42, "x1", "Extra")]


def test_invalid_arguments(tmp_path):
    record = _record(tmp_path, [np.arange(100)])
    annotations = _annotations([10])
    with pytest.raises(TypeError, match="RecordData"):
        average_beats(record.to_legacy_record(), annotations)
    with pytest.raises(TypeError, match="Annotation"):
        average_beats(record, np.array([10]))
    with pytest.raises(TypeError, match="labels"):
        average_beats(record, annotations, labels=[1])
    with pytest.raises(ValueError, match="start"):
        average_beats(record, annotations, start=0.1, stop=0)
    with pytest.raises(ValueError, match="stop"):
        average_beats(record, annotations, stop=np.nan)


def test_segmented_record_data_is_not_supported():
    path = "sample-data/multi-segment/fixed1/v102s"
    segments = wfdb.read_segments(path, layout="uniform")
    with pytest.raises(TypeError, match="SegmentedRecordData"):
        average_beats(segments, _annotations([10]))
