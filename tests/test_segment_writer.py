"""Writing multi-segment records one segment at a time."""

import datetime
import json
import os
import re
import warnings

import fsspec
import numpy as np
import pytest

import wfdb

START = datetime.datetime(2020, 1, 1, 12)


def _seconds(value):
    return datetime.timedelta(seconds=value)


def _header_lines(path):
    with open(path) as header:
        return header.read().splitlines()


def _write_two_segments(path, **options):
    """Write 1000 frames of II, then 500 frames of II and Pleth 20 s later."""
    t = np.arange(1000) / 100
    with wfdb.SegmentedRecordWriter(path, fs=100, formats="16", **options) as writer:
        writer.add(np.sin(t)[:, None], start=START, channel_names=["II"], units=["mV"])
        writer.add(
            np.c_[5 * np.sin(t[:500]), 50 * np.cos(t[:500])],
            start=START + _seconds(20),
            channel_names=["II", "Pleth"],
            units=["mV", "NU"],
        )
    return t


def test_gap_from_start_times(tmp_path):
    """A gap between two segments is written as a ~ segment."""
    t = _write_two_segments(tmp_path / "rec")

    assert _header_lines(tmp_path / "rec.hea") == [
        "rec/4 2 100 2500 12:00:00 01/01/2020",
        "rec_layout 0",
        "rec_0001 1000",
        "~ 1000",
        "rec_0002 500",
    ]
    assert wfdb.check_record(str(tmp_path / "rec")) == []

    record = wfdb.read_record(tmp_path / "rec", layout="uniform")
    values = record.signals.values
    assert record.metadata.base_datetime == START
    np.testing.assert_allclose(values[:1000, 0], np.sin(t), atol=1e-4)
    assert np.isnan(values[:1000, 1]).all()
    assert np.isnan(values[1000:2000]).all()
    np.testing.assert_allclose(values[2000:, 0], 5 * np.sin(t[:500]), atol=1e-3)
    np.testing.assert_allclose(values[2000:, 1], 50 * np.cos(t[:500]), atol=1e-2)

    segment = wfdb.read_header(tmp_path / "rec_0002")
    assert segment.base_datetime == START + _seconds(20)


def test_layout_header(tmp_path):
    """The layout header lists every signal, with ~ and format 0."""
    _write_two_segments(tmp_path / "rec")

    layout = wfdb.read_header(tmp_path / "rec_layout")
    assert [signal.name for signal in layout.signals] == ["II", "Pleth"]
    assert {signal.file_name for signal in layout.signals} == {"~"}
    assert {signal.format for signal in layout.signals} == {"0"}
    # The name comes after the five fields that come before it, so that
    # WFDB C reads it as the name.
    for line in _header_lines(tmp_path / "rec_layout.hea")[1:]:
        assert line.split()[3:8] == ["0"] * 5


def test_layout_gain_is_the_largest_segment_gain(tmp_path):
    """Each layout gain is the largest gain of its signal in any segment."""
    _write_two_segments(tmp_path / "rec")

    gains = {
        name: max(
            signal.adc_gain
            for segment in ("rec_0001", "rec_0002")
            for signal in wfdb.read_header(tmp_path / segment).signals
            if signal.name == name
        )
        for name in ("II", "Pleth")
    }
    layout = wfdb.read_header(tmp_path / "rec_layout")
    assert {signal.name: signal.adc_gain for signal in layout.signals} == gains


def test_layout_calibration(tmp_path):
    """A given layout gain is used, with a warning if it loses precision."""
    with pytest.warns(UserWarning, match="loses precision"):
        _write_two_segments(tmp_path / "rec", layout_calibration={"II": (100.0, 0)})

    layout = wfdb.read_header(tmp_path / "rec_layout")
    assert (layout.signals[0].adc_gain, layout.signals[0].baseline) == (100.0, 0)


def test_contiguous_segments(tmp_path):
    """Segments without a start time follow each other without a gap."""
    with wfdb.SegmentedRecordWriter(tmp_path / "rec", fs=10, formats="16") as writer:
        for value in (1.0, 2.0):
            writer.add(np.full((5, 1), value), channel_names=["x"], units=["mV"])
        assert writer.n_frames == 10

    assert _header_lines(tmp_path / "rec.hea") == [
        "rec/3 1 10 10",
        "rec_layout 0",
        "rec_0001 5",
        "rec_0002 5",
    ]
    values = wfdb.read_record(tmp_path / "rec", layout="uniform").signals.values
    np.testing.assert_allclose(values[:, 0], [1] * 5 + [2] * 5, atol=1e-4)


@pytest.mark.parametrize(
    ("tolerance", "expected"),
    [
        (None, ["rec_0001 5", "~ 1", "rec_0002 5"]),
        (_seconds(0.1), ["rec_0001 5", "rec_0002 5"]),
    ],
)
def test_tolerance(tmp_path, tolerance, expected):
    """A segment that starts within the tolerance follows without a gap."""
    with wfdb.SegmentedRecordWriter(
        tmp_path / "rec", fs=10, formats="16", tolerance=tolerance
    ) as writer:
        writer.add(np.ones((5, 1)), start=START, channel_names=["x"], units=["mV"])
        writer.add(
            np.ones((5, 1)),
            start=START + _seconds(0.6),
            channel_names=["x"],
            units=["mV"],
        )

    assert _header_lines(tmp_path / "rec.hea")[2:] == expected


def test_start_times_round_to_the_nearest_frame(tmp_path):
    """Start times are rounded to the nearest frame, with halves up."""
    with wfdb.SegmentedRecordWriter(tmp_path / "rec", fs=10, formats="16") as writer:
        writer.add(np.ones((5, 1)), start=START, channel_names=["x"], units=["mV"])
        writer.add(
            np.ones((5, 1)),
            start=START + _seconds(0.75),
            channel_names=["x"],
            units=["mV"],
        )

    assert _header_lines(tmp_path / "rec.hea")[3] == "~ 3"


def test_record_start_before_first_segment(tmp_path):
    """A record that starts before its first segment begins with a gap."""
    with wfdb.SegmentedRecordWriter(
        tmp_path / "rec", fs=10, formats="16", start=START
    ) as writer:
        writer.add(
            np.ones((5, 1)),
            start=START + _seconds(1),
            channel_names=["x"],
            units=["mV"],
        )

    assert _header_lines(tmp_path / "rec.hea")[1:] == [
        "rec_layout 0",
        "~ 10",
        "rec_0001 5",
    ]
    assert wfdb.check_record(str(tmp_path / "rec")) == []


def test_overlap_is_an_error_and_nothing_is_written(tmp_path):
    """A segment that starts before the previous one ends is an error."""
    with pytest.raises(ValueError, match="before the previous segment ends"):
        with wfdb.SegmentedRecordWriter(tmp_path / "rec", fs=10, formats="16") as w:
            w.add(np.ones((10, 1)), start=START, channel_names=["x"], units=["mV"])
            w.add(
                np.ones((10, 1)),
                start=START + _seconds(0.5),
                channel_names=["x"],
                units=["mV"],
            )

    assert os.listdir(tmp_path) == []


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"channel_names": ["x"], "units": ["uV"]}, "units of 'x'"),
        (
            {
                "channel_names": ["x"],
                "units": ["mV"],
                "samples_per_frame": [2],
            },
            "samples per frame of 'x'",
        ),
    ],
)
def test_signals_must_match_earlier_segments(tmp_path, options, message):
    """A rejected segment leaves the writer usable and writes no files."""
    with wfdb.SegmentedRecordWriter(tmp_path / "rec", fs=10, formats="16") as writer:
        writer.add(np.ones((5, 1)), channel_names=["x"], units=["mV"])
        values = (
            np.ones((5, 1)) if "samples_per_frame" not in options else [np.ones(10)]
        )
        with pytest.raises(ValueError, match=message):
            writer.add(values, **options)
        writer.add(np.ones((5, 1)), channel_names=["x"], units=["mV"])

    assert sorted(os.listdir(tmp_path)) == [
        "rec.hea",
        "rec_0001.dat",
        "rec_0001.hea",
        "rec_0002.dat",
        "rec_0002.hea",
        "rec_layout.hea",
    ]


def test_signal_frequencies(tmp_path):
    """Signal frequencies set the samples per frame."""
    with wfdb.SegmentedRecordWriter(tmp_path / "rec", fs=125, formats="16") as writer:
        writer.add(
            [np.zeros(250), np.zeros(125)],
            signal_fs=[250, 125],
            channel_names=["II", "ABP"],
            units=["mV", "mmHg"],
        )

    layout = wfdb.read_header(tmp_path / "rec_layout")
    assert [signal.samples_per_frame for signal in layout.signals] == [2, 1]
    assert wfdb.read_header(tmp_path / "rec").n_frames == 125


def test_signal_frequency_must_be_a_whole_multiple(tmp_path):
    """A signal frequency that isn't a whole multiple is an error."""
    with wfdb.SegmentedRecordWriter(tmp_path / "rec", fs=60, formats="16") as writer:
        with pytest.raises(ValueError, match="not a whole multiple"):
            writer.add(
                [np.zeros(100)],
                signal_fs=[100],
                channel_names=["II"],
                units=["mV"],
            )
        writer.abort()
    assert os.listdir(tmp_path) == []


def test_fixed_layout(tmp_path):
    """A fixed-layout record has no layout segment, and the same signals."""
    with wfdb.SegmentedRecordWriter(
        tmp_path / "rec", fs=10, layout="fixed", formats="16"
    ) as writer:
        writer.add(
            np.ones((5, 2)), start=START, channel_names=["a", "b"], units=["mV"] * 2
        )
        with pytest.raises(ValueError, match="same signals in the same order"):
            writer.add(np.ones((5, 2)), channel_names=["b", "a"], units=["mV"] * 2)
        writer.add(
            np.ones((5, 2)),
            start=START + _seconds(1),
            channel_names=["a", "b"],
            units=["mV"] * 2,
        )

    assert _header_lines(tmp_path / "rec.hea")[1:] == [
        "rec_0001 5",
        "~ 5",
        "rec_0002 5",
    ]
    assert wfdb.check_record(str(tmp_path / "rec")) == []


def test_record_data(tmp_path):
    """A RecordData is written with its own names, units and calibration."""
    first = wfdb.read_record("sample-data/100", layout="uniform", stop=500)
    second = wfdb.read_record("sample-data/100", layout="uniform", start=500, stop=1000)
    with wfdb.SegmentedRecordWriter(tmp_path / "rec", fs=360) as writer:
        writer.add(first, start=START)
        writer.add(second, start=START + _seconds(2))

    record = wfdb.read_record(tmp_path / "rec", layout="uniform")
    values = record.signals.values
    np.testing.assert_allclose(values[:500], first.signals.values)
    assert np.isnan(values[500:720]).all()
    np.testing.assert_allclose(values[720:], second.signals.values)
    assert [signal.name for signal in record.metadata.signals] == ["MLII", "V5"]


def test_record_data_must_have_the_record_frequency(tmp_path):
    """A RecordData with another sampling frequency is an error."""
    data = wfdb.read_record("sample-data/100", layout="uniform", stop=10)
    with wfdb.SegmentedRecordWriter(tmp_path / "rec", fs=250) as writer:
        with pytest.raises(ValueError, match="sampling frequency"):
            writer.add(data)
        writer.abort()


def test_archive(tmp_path):
    """A record can be written to a .wfdb archive."""
    _write_two_segments(tmp_path / "rec.wfdb")

    assert os.listdir(tmp_path) == ["rec.wfdb"]
    values = wfdb.read_record(tmp_path / "rec.wfdb", layout="uniform").signals.values
    assert values.shape == (2500, 2)
    assert np.isnan(values[1000:2000]).all()


def test_cloud(tmp_path):
    """A record can be written to cloud storage, and isn't if an error occurs."""
    _write_two_segments("memory://segment-writer/rec")

    values = wfdb.read_record(
        "memory://segment-writer/rec", layout="uniform"
    ).signals.values
    assert values.shape == (2500, 2)

    with pytest.raises(ValueError, match="units"):
        with wfdb.SegmentedRecordWriter(
            "memory://segment-writer/failed", fs=10, formats="16"
        ) as writer:
            writer.add(np.ones((5, 1)), channel_names=["x"], units=["mV"])
            writer.add(np.ones((5, 1)), channel_names=["x"], units=["uV"])
    fs = fsspec.filesystem("memory")
    assert not fs.glob("/segment-writer/failed*")


def test_archive_streams_files(tmp_path, monkeypatch):
    """Staged files are copied into an archive from disk, not read into memory."""

    def fail(self, name, data):
        raise AssertionError(f"{name} was read into memory")

    monkeypatch.setattr(wfdb.io.archive.WFDBArchive, "write", fail)
    _write_two_segments(tmp_path / "rec.wfdb")
    assert wfdb.read_header(tmp_path / "rec.wfdb").n_frames == 2500


def test_daylight_saving_change(tmp_path):
    """Times with a time zone are compared in UTC."""
    zoneinfo = pytest.importorskip("zoneinfo")
    try:
        new_york = zoneinfo.ZoneInfo("America/New_York")
    except zoneinfo.ZoneInfoNotFoundError:
        pytest.skip("No time zone database")
    # The clocks go back at 02:00, so 01:30 happens twice, an hour apart.
    first = datetime.datetime(2026, 11, 1, 1, 30, tzinfo=new_york)
    second = datetime.datetime(2026, 11, 1, 1, 30, fold=1, tzinfo=new_york)
    with wfdb.SegmentedRecordWriter(tmp_path / "rec", fs=1, formats="16") as writer:
        writer.add(np.ones((10, 1)), start=first, channel_names=["x"], units=["mV"])
        writer.add(np.ones((10, 1)), start=second, channel_names=["x"], units=["mV"])

    lines = _header_lines(tmp_path / "rec.hea")
    assert lines[0] == "rec/4 1 1 3610 01:30:00 01/11/2026"
    assert lines[3:] == ["~ 3590", "rec_0002 10"]
    # Headers give the local start time plus the time since.
    segment = wfdb.read_header(tmp_path / "rec_0002")
    assert segment.base_datetime == datetime.datetime(2026, 11, 1, 2, 30)


def test_time_zones_cannot_be_mixed(tmp_path):
    """Start times must all have a time zone, or all have none."""
    with wfdb.SegmentedRecordWriter(tmp_path / "rec", fs=1, formats="16") as writer:
        writer.add(np.ones((10, 1)), start=START, channel_names=["x"], units=["mV"])
        with pytest.raises(ValueError, match="time zone"):
            writer.add(
                np.ones((10, 1)),
                start=START.replace(tzinfo=datetime.UTC),
                channel_names=["x"],
                units=["mV"],
            )


def test_record_without_a_start_time_cannot_have_gaps(tmp_path):
    """A start time after untimed segments is an error."""
    with wfdb.SegmentedRecordWriter(tmp_path / "rec", fs=10, formats="16") as writer:
        writer.add(np.ones((5, 1)), channel_names=["x"], units=["mV"])
        with pytest.raises(ValueError, match="without a start time"):
            writer.add(np.ones((5, 1)), start=START, channel_names=["x"], units=["mV"])


def test_closing_without_segments_is_an_error(tmp_path):
    """A record must have at least one segment."""
    with pytest.raises(ValueError, match="No segments"):
        with wfdb.SegmentedRecordWriter(tmp_path / "rec", fs=10):
            pass
    assert os.listdir(tmp_path) == []


@pytest.mark.parametrize("name", ["x" * 44, "-rec", "rec.1"])
def test_record_names(tmp_path, name):
    """The record name must leave room for the segment names."""
    with pytest.raises(ValueError, match="record name"):
        wfdb.SegmentedRecordWriter(tmp_path / name, fs=10)


def test_write_segments_layout_header(tmp_path):
    """write_segments writes every field before a layout signal's name."""
    data = wfdb.read_segments(
        "sample-data/multi-segment/s25047/s25047-2704-05-04-10-44", layout="uniform"
    )
    wfdb.write_segments(tmp_path / "out", data, formats="16")

    lines = _header_lines(tmp_path / "out_layout.hea")[1:]
    assert [line.split()[3:] for line in lines] == [
        ["0", "0", "0", "0", "0", "II"],
        ["0", "0", "0", "0", "0", "V"],
        ["0", "0", "0", "0", "0", "ABP"],
    ]


def _source_record(tmp_path, name, channels, *, fs=100, kind="digital"):
    """Write a single-segment record with explicit calibration and read it."""
    dat_name = f"{name}.dat"
    arrays = [np.asarray(channel["samples"], dtype="<i2") for channel in channels]
    interleaved = np.column_stack(arrays)
    (tmp_path / dat_name).write_bytes(interleaved.tobytes())

    lines = [f"{name} {len(channels)} {fs} {interleaved.shape[0]}"]
    for index, channel in enumerate(channels):
        column = interleaved[:, index]
        init_value = int(column[0])
        checksum = (int(np.sum(column, dtype=np.int64)) + 32768) % 65536 - 32768
        gain = channel.get("gain")
        gain_text = "0" if gain is None else str(gain)
        baseline = channel.get("baseline")
        units = channel.get("units", "mV")
        adc_zero = channel.get("adc_zero", 0)
        if baseline is None:
            calibration = f"{gain_text}/{units}"
        else:
            calibration = f"{gain_text}({baseline})/{units}"
        lines.append(
            f"{dat_name} 16 {calibration} 16 {adc_zero} "
            f"{init_value} {checksum} 0 {channel['name']}"
        )

    (tmp_path / f"{name}.hea").write_text("\n".join(lines) + "\n")
    return wfdb.read_record(tmp_path / name, kind=kind, layout="uniform")


@pytest.mark.parametrize("header_encoding", ["classic", "json"])
@pytest.mark.parametrize("kind", ["digital", "physical"])
@pytest.mark.parametrize(
    ("baseline", "adc_zero", "units", "expected_baseline"),
    [
        (12, 0, "mV", 12),
        (None, 1024, "uV", 1024),
    ],
)
def test_uncalibrated_single_segment(
    tmp_path, header_encoding, kind, baseline, adc_zero, units, expected_baseline
):
    """A single uncalibrated segment stays uncalibrated in the layout header."""
    samples = np.array(
        [
            expected_baseline - 200,
            expected_baseline,
            expected_baseline + 50,
            expected_baseline + 300,
        ],
        dtype=np.int16,
    )
    source = _source_record(
        tmp_path,
        "src",
        [
            {
                "name": "x",
                "samples": samples,
                "gain": None,
                "baseline": baseline,
                "adc_zero": adc_zero,
                "units": units,
            }
        ],
        kind=kind,
    )

    with wfdb.SegmentedRecordWriter(
        tmp_path / "rec", fs=100, header_encoding=header_encoding
    ) as writer:
        writer.add(source)

    layout_text = (tmp_path / "rec_layout.hea").read_text()
    assert "None" not in layout_text
    if header_encoding == "classic":
        signal_line = layout_text.splitlines()[1]
        assert signal_line.split()[2] == f"0({expected_baseline})/{units}"
    else:
        payload = json.loads(layout_text)
        signal_obj = payload["files"][0]["signals"][0]
        assert "adc_gain" not in signal_obj
        assert signal_obj["baseline"] == expected_baseline
        assert signal_obj["units"] == units

    layout = wfdb.read_header(tmp_path / "rec_layout")
    assert (layout.signals[0].adc_gain, layout.signals[0].baseline) == (
        None,
        expected_baseline,
    )
    assert layout.signals[0].units == units

    master = wfdb.read_header(tmp_path / "rec")
    assert master.n_signals == 1
    assert master.n_frames == len(samples)
    assert master.layout == "variable"
    assert [(seg.name, seg.n_frames) for seg in master.segments] == [
        ("rec_layout", 0),
        ("rec_0001", len(samples)),
    ]
    assert wfdb.check_record(str(tmp_path / "rec")) == []

    expected_physical = (samples.astype(np.float64) - expected_baseline) / 200.0
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        digital = wfdb.read_record(tmp_path / "rec", kind="digital", layout="uniform")
    assert (
        digital.metadata.signals[0].adc_gain,
        digital.metadata.signals[0].baseline,
    ) == (None, expected_baseline)
    assert not np.any(np.ma.getmaskarray(digital.signals.values))
    np.testing.assert_array_equal(np.ma.getdata(digital.signals.values[:, 0]), samples)
    np.testing.assert_allclose(
        digital.to_physical().signals.values[:, 0], expected_physical
    )

    physical = wfdb.read_record(tmp_path / "rec", kind="physical", layout="uniform")
    np.testing.assert_allclose(physical.signals.values[:, 0], expected_physical)

    segmented = wfdb.read_segments(tmp_path / "rec", kind="digital", layout="uniform")
    assert (
        segmented.channel_header.signals[0].adc_gain,
        segmented.channel_header.signals[0].baseline,
    ) == (None, expected_baseline)
    assert (
        segmented.metadata.channels[0].logical.adc_gain,
        segmented.metadata.channels[0].logical.baseline,
    ) == (None, expected_baseline)
    seg_signal = segmented.segments[0].data.metadata.signals[0]
    assert (seg_signal.adc_gain, seg_signal.baseline) == (None, expected_baseline)
    np.testing.assert_array_equal(
        np.ma.getdata(segmented.segments[0].data.signals.values[:, 0]), samples
    )


@pytest.mark.parametrize("header_encoding", ["classic", "json"])
@pytest.mark.parametrize("baselines", [(0, 0), (10, 10), (10, 25)])
def test_uncalibrated_multiple_segments(tmp_path, header_encoding, baselines):
    """All-uncalibrated segments stay uncalibrated with the first baseline."""
    first_base, second_base = baselines
    first_samples = np.array(
        [first_base - 100, first_base, first_base + 200, first_base + 300],
        dtype=np.int16,
    )
    second_samples = np.array(
        [second_base - 200, second_base + 50, second_base + 100, second_base + 400],
        dtype=np.int16,
    )
    first = _source_record(
        tmp_path,
        "src1",
        [{"name": "x", "samples": first_samples, "gain": None, "baseline": first_base}],
    )
    second = _source_record(
        tmp_path,
        "src2",
        [
            {
                "name": "x",
                "samples": second_samples,
                "gain": None,
                "baseline": second_base,
            }
        ],
    )

    with wfdb.SegmentedRecordWriter(
        tmp_path / "rec", fs=100, header_encoding=header_encoding
    ) as writer:
        writer.add(first)
        writer.add(second)

    assert "None" not in (tmp_path / "rec_layout.hea").read_text()
    layout = wfdb.read_header(tmp_path / "rec_layout")
    assert (layout.signals[0].adc_gain, layout.signals[0].baseline) == (
        None,
        first_base,
    )
    assert wfdb.check_record(str(tmp_path / "rec")) == []

    expected_digital = np.concatenate(
        [first_samples, second_samples + (first_base - second_base)]
    )
    expected_physical = np.concatenate(
        [
            (first_samples.astype(np.float64) - first_base) / 200.0,
            (second_samples.astype(np.float64) - second_base) / 200.0,
        ]
    )

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        digital = wfdb.read_record(tmp_path / "rec", kind="digital", layout="uniform")
    assert not np.any(np.ma.getmaskarray(digital.signals.values))
    np.testing.assert_array_equal(
        np.ma.getdata(digital.signals.values[:, 0]), expected_digital
    )

    physical = wfdb.read_record(tmp_path / "rec", kind="physical", layout="uniform")
    np.testing.assert_allclose(physical.signals.values[:, 0], expected_physical)
    np.testing.assert_allclose(
        digital.to_physical().signals.values[:, 0], expected_physical
    )

    segmented = wfdb.read_segments(tmp_path / "rec", kind="digital", layout="uniform")
    assert (
        segmented.channel_header.signals[0].adc_gain,
        segmented.channel_header.signals[0].baseline,
    ) == (None, first_base)
    assert (
        segmented.metadata.channels[0].logical.adc_gain,
        segmented.metadata.channels[0].logical.baseline,
    ) == (None, first_base)
    assert [
        (seg.data.metadata.signals[0].adc_gain, seg.data.metadata.signals[0].baseline)
        for seg in segmented.segments
    ] == [(None, first_base), (None, second_base)]


@pytest.mark.parametrize("header_encoding", ["classic", "json"])
@pytest.mark.parametrize(
    ("first_cal", "second_cal", "expected_layout"),
    [
        ((None, 10), (100.0, 25), (200.0, 10)),
        ((100.0, 25), (None, 10), (200.0, 10)),
        ((None, 10), (200.0, 25), (200.0, 25)),
        ((200.0, 25), (None, 10), (200.0, 25)),
        ((None, 10), (400.0, 25), (400.0, 25)),
        ((400.0, 25), (None, 10), (400.0, 25)),
    ],
)
def test_mixed_uncalibrated_and_calibrated_segments(
    tmp_path, header_encoding, first_cal, second_cal, expected_layout
):
    """Mixed segments compare uncalibrated channels at gain 200."""
    first_gain, first_base = first_cal
    second_gain, second_base = second_cal
    first_samples = np.array(
        [first_base - 100, first_base, first_base + 50, first_base + 200],
        dtype=np.int16,
    )
    second_samples = np.array(
        [second_base - 200, second_base + 25, second_base + 100, second_base + 300],
        dtype=np.int16,
    )
    first = _source_record(
        tmp_path,
        "src1",
        [
            {
                "name": "x",
                "samples": first_samples,
                "gain": first_gain,
                "baseline": first_base,
            }
        ],
    )
    second = _source_record(
        tmp_path,
        "src2",
        [
            {
                "name": "x",
                "samples": second_samples,
                "gain": second_gain,
                "baseline": second_base,
            }
        ],
    )

    with wfdb.SegmentedRecordWriter(
        tmp_path / "rec", fs=100, header_encoding=header_encoding
    ) as writer:
        writer.add(first)
        writer.add(second)

    assert "None" not in (tmp_path / "rec_layout.hea").read_text()
    layout = wfdb.read_header(tmp_path / "rec_layout")
    assert (layout.signals[0].adc_gain, layout.signals[0].baseline) == expected_layout
    assert wfdb.check_record(str(tmp_path / "rec")) == []

    first_eff = 200.0 if first_gain is None else first_gain
    second_eff = 200.0 if second_gain is None else second_gain
    expected_physical = np.concatenate(
        [
            (first_samples.astype(np.float64) - first_base) / first_eff,
            (second_samples.astype(np.float64) - second_base) / second_eff,
        ]
    )

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        digital = wfdb.read_record(tmp_path / "rec", kind="digital", layout="uniform")
    assert not np.any(np.ma.getmaskarray(digital.signals.values))
    np.testing.assert_allclose(
        digital.to_physical().signals.values[:, 0], expected_physical
    )

    physical = wfdb.read_record(tmp_path / "rec", kind="physical", layout="uniform")
    np.testing.assert_allclose(physical.signals.values[:, 0], expected_physical)

    segmented = wfdb.read_segments(tmp_path / "rec", kind="digital", layout="uniform")
    assert (
        segmented.channel_header.signals[0].adc_gain,
        segmented.channel_header.signals[0].baseline,
    ) == expected_layout
    assert (
        segmented.metadata.channels[0].logical.adc_gain,
        segmented.metadata.channels[0].logical.baseline,
    ) == expected_layout
    assert [
        (seg.data.metadata.signals[0].adc_gain, seg.data.metadata.signals[0].baseline)
        for seg in segmented.segments
    ] == [first_cal, second_cal]


@pytest.mark.parametrize("header_encoding", ["classic", "json"])
@pytest.mark.parametrize(
    ("segments", "layout_cal", "warn_gain"),
    [
        ([(None, 12)], (100.0, 5), "200.0"),
        ([(None, 12)], (200.0, 5), None),
        ([(None, 12)], (400.0, -3), None),
        ([(None, 12), (100.0, 0)], (150.0, 5), "200.0"),
        ([(None, 12), (400.0, 0)], (300.0, 5), "400.0"),
        ([(None, 12), (400.0, 0)], (400.0, 5), None),
    ],
)
def test_uncalibrated_with_layout_calibration(
    tmp_path, header_encoding, segments, layout_cal, warn_gain
):
    """layout_calibration compares uncalibrated segments against gain 200."""
    sources = []
    expected_physical_parts = []
    for index, (gain, base) in enumerate(segments):
        samples = np.array(
            [base - 400, base, base + 200, base + 400],
            dtype=np.int16,
        )
        sources.append(
            _source_record(
                tmp_path,
                f"src{index}",
                [{"name": "x", "samples": samples, "gain": gain, "baseline": base}],
            )
        )
        eff_gain = 200.0 if gain is None else gain
        expected_physical_parts.append((samples.astype(np.float64) - base) / eff_gain)
    expected_physical = np.concatenate(expected_physical_parts)

    if warn_gain is not None:
        with pytest.warns(
            UserWarning, match=rf"{re.escape(warn_gain)}.*loses precision"
        ):
            with wfdb.SegmentedRecordWriter(
                tmp_path / "rec",
                fs=100,
                layout_calibration={"x": layout_cal},
                header_encoding=header_encoding,
            ) as writer:
                for source in sources:
                    writer.add(source)
    else:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            with wfdb.SegmentedRecordWriter(
                tmp_path / "rec",
                fs=100,
                layout_calibration={"x": layout_cal},
                header_encoding=header_encoding,
            ) as writer:
                for source in sources:
                    writer.add(source)

    assert "None" not in (tmp_path / "rec_layout.hea").read_text()
    layout = wfdb.read_header(tmp_path / "rec_layout")
    assert (layout.signals[0].adc_gain, layout.signals[0].baseline) == layout_cal
    assert wfdb.check_record(str(tmp_path / "rec")) == []

    physical = wfdb.read_record(tmp_path / "rec", kind="physical", layout="uniform")
    np.testing.assert_allclose(physical.signals.values[:, 0], expected_physical)

    if warn_gain is None:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            digital = wfdb.read_record(
                tmp_path / "rec", kind="digital", layout="uniform"
            )
    else:
        with pytest.warns(RuntimeWarning, match="Loss of precision"):
            digital = wfdb.read_record(
                tmp_path / "rec", kind="digital", layout="uniform"
            )
    assert (
        digital.metadata.signals[0].adc_gain,
        digital.metadata.signals[0].baseline,
    ) == layout_cal
    np.testing.assert_allclose(
        digital.to_physical().signals.values[:, 0], expected_physical
    )

    segmented = wfdb.read_segments(tmp_path / "rec", kind="digital", layout="uniform")
    assert (
        segmented.channel_header.signals[0].adc_gain,
        segmented.channel_header.signals[0].baseline,
    ) == layout_cal
    assert (
        segmented.metadata.channels[0].logical.adc_gain,
        segmented.metadata.channels[0].logical.baseline,
    ) == layout_cal
    assert [
        (seg.data.metadata.signals[0].adc_gain, seg.data.metadata.signals[0].baseline)
        for seg in segmented.segments
    ] == segments


@pytest.mark.parametrize("header_encoding", ["classic", "json"])
def test_multichannel_mixed_calibrated_and_uncalibrated(tmp_path, header_encoding):
    """Calibrated and uncalibrated channels work together across segments and gaps."""
    ii_samples = np.array([-390, 10, 210, 410], dtype=np.int16)
    raw1_samples = np.array([-205, -5, 95, 195], dtype=np.int16)
    raw2_samples = np.array([-185, 15, 215, 415], dtype=np.int16)
    pleth_samples = np.array([-100, 0, 50, 200], dtype=np.int16)

    seg1 = _source_record(
        tmp_path,
        "src1",
        [
            {
                "name": "II",
                "samples": ii_samples,
                "gain": 400.0,
                "baseline": 10,
                "units": "mV",
            },
            {
                "name": "Raw",
                "samples": raw1_samples,
                "gain": None,
                "baseline": -5,
                "units": "mV",
            },
        ],
    )
    seg2 = _source_record(
        tmp_path,
        "src2",
        [
            {
                "name": "Raw",
                "samples": raw2_samples,
                "gain": None,
                "baseline": 15,
                "units": "mV",
            },
            {
                "name": "Pleth",
                "samples": pleth_samples,
                "gain": 100.0,
                "baseline": 0,
                "units": "NU",
            },
        ],
    )

    with wfdb.SegmentedRecordWriter(
        tmp_path / "rec", fs=100, header_encoding=header_encoding
    ) as writer:
        writer.add(seg1, start=START)
        writer.add(seg2, start=START + _seconds(0.1))

    assert "None" not in (tmp_path / "rec_layout.hea").read_text()
    layout = wfdb.read_header(tmp_path / "rec_layout")
    assert [
        (sig.name, sig.adc_gain, sig.baseline, sig.units) for sig in layout.signals
    ] == [
        ("II", 400.0, 10, "mV"),
        ("Raw", None, -5, "mV"),
        ("Pleth", 100.0, 0, "NU"),
    ]

    master = wfdb.read_header(tmp_path / "rec")
    assert master.n_signals == 3
    assert master.n_frames == 14
    assert master.layout == "variable"
    assert [(seg.name, seg.n_frames) for seg in master.segments] == [
        ("rec_layout", 0),
        ("rec_0001", 4),
        ("~", 6),
        ("rec_0002", 4),
    ]
    assert wfdb.check_record(str(tmp_path / "rec")) == []

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        digital = wfdb.read_record(tmp_path / "rec", kind="digital", layout="uniform")
    assert [
        (sig.name, sig.adc_gain, sig.baseline) for sig in digital.metadata.signals
    ] == [
        ("II", 400.0, 10),
        ("Raw", None, -5),
        ("Pleth", 100.0, 0),
    ]
    mask = np.ma.getmaskarray(digital.signals.values)
    expected_mask = np.ones((14, 3), dtype=bool)
    expected_mask[:4, :2] = False
    expected_mask[10:, 1:] = False
    np.testing.assert_array_equal(mask, expected_mask)

    data = np.ma.getdata(digital.signals.values)
    np.testing.assert_array_equal(data[:4, 0], ii_samples)
    np.testing.assert_array_equal(data[:4, 1], raw1_samples)
    np.testing.assert_array_equal(data[10:, 1], raw2_samples - 20)
    np.testing.assert_array_equal(data[10:, 2], pleth_samples)

    expected_physical = np.full((14, 3), np.nan, dtype=np.float64)
    expected_physical[:4, 0] = (ii_samples.astype(np.float64) - 10) / 400.0
    expected_physical[:4, 1] = (raw1_samples.astype(np.float64) - (-5)) / 200.0
    expected_physical[10:, 1] = (raw2_samples.astype(np.float64) - 15) / 200.0
    expected_physical[10:, 2] = pleth_samples.astype(np.float64) / 100.0

    physical = wfdb.read_record(tmp_path / "rec", kind="physical", layout="uniform")
    np.testing.assert_allclose(
        physical.signals.values, expected_physical, equal_nan=True
    )
    np.testing.assert_allclose(
        digital.to_physical().signals.values, expected_physical, equal_nan=True
    )

    segmented = wfdb.read_segments(tmp_path / "rec", kind="digital", layout="uniform")
    assert [
        (sig.name, sig.adc_gain, sig.baseline)
        for sig in segmented.channel_header.signals
    ] == [
        ("II", 400.0, 10),
        ("Raw", None, -5),
        ("Pleth", 100.0, 0),
    ]
    assert [
        (seg.name, seg.master_start, seg.master_stop) for seg in segmented.segments
    ] == [
        ("rec_0001", 0, 4),
        ("~", 4, 10),
        ("rec_0002", 10, 14),
    ]
    assert segmented.segments[1].data is None
    assert [
        (sig.name, sig.adc_gain, sig.baseline)
        for sig in segmented.segments[0].data.metadata.signals
    ] == [("II", 400.0, 10), ("Raw", None, -5)]
    assert [
        (sig.name, sig.adc_gain, sig.baseline)
        for sig in segmented.segments[2].data.metadata.signals
    ] == [("Raw", None, 15), ("Pleth", 100.0, 0)]
    np.testing.assert_array_equal(
        np.ma.getdata(segmented.segments[0].data.signals.values[:, 0]), ii_samples
    )
    np.testing.assert_array_equal(
        np.ma.getdata(segmented.segments[0].data.signals.values[:, 1]), raw1_samples
    )
    np.testing.assert_array_equal(
        np.ma.getdata(segmented.segments[2].data.signals.values[:, 0]), raw2_samples
    )
    np.testing.assert_array_equal(
        np.ma.getdata(segmented.segments[2].data.signals.values[:, 1]), pleth_samples
    )
