"""Splitting timestamped samples into segments."""

import datetime

import numpy as np
import pytest

import wfdb

START = datetime.datetime(2020, 1, 1, 12)


def _summary(segments):
    return [(segment.start, segment.stop, segment.n_frames) for segment in segments]


def test_contiguous_samples():
    """Samples one frame apart form one segment."""
    segments = wfdb.split_segments(np.arange(100) / 10, fs=10)
    assert _summary(segments) == [(0, 100, 100)]
    np.testing.assert_array_equal(segments[0].frames, np.arange(100))
    assert (segments[0].frame, segments[0].start_time) == (0, 0.0)


@pytest.mark.parametrize(
    ("max_gap", "expected"),
    [
        (None, [(0, 10, 10), (10, 20, 10)]),
        (0.2, [(0, 10, 10), (10, 20, 10)]),
        (0.3, [(0, 20, 23)]),
        (datetime.timedelta(seconds=1), [(0, 20, 23)]),
        (np.timedelta64(200_000_000, "ns"), [(0, 10, 10), (10, 20, 10)]),
        (np.timedelta64(300, "ms"), [(0, 20, 23)]),
        (np.timedelta64(2 * 10**17, "as"), [(0, 10, 10), (10, 20, 10)]),
    ],
)
def test_gaps(max_gap, expected):
    """A gap up to max_gap is filled, and a longer gap starts a segment."""
    times = np.r_[np.arange(10), np.arange(13, 23)] / 10
    assert _summary(wfdb.split_segments(times, fs=10, max_gap=max_gap)) == expected


def test_fill():
    """fill puts missing samples in the gaps."""
    times = np.r_[np.arange(3), np.arange(5, 7)] / 10
    values = np.c_[np.arange(5), 10 * np.arange(5)]
    (segment,) = wfdb.split_segments(times, fs=10, max_gap=1)

    np.testing.assert_array_equal(
        segment.fill(values),
        [
            [0, 0],
            [1, 10],
            [2, 20],
            [np.nan, np.nan],
            [np.nan, np.nan],
            [3, 30],
            [4, 40],
        ],
    )
    np.testing.assert_array_equal(
        segment.fill(values[:, 0]), [0, 1, 2, np.nan, np.nan, 3, 4]
    )


def test_datetimes():
    """Datetimes give segment start times as datetimes."""
    times = [START + datetime.timedelta(seconds=i / 4) for i in range(8)]
    times += [START + datetime.timedelta(seconds=10 + i / 4) for i in range(4)]
    segments = wfdb.split_segments(times, fs=4, max_gap=1)

    assert _summary(segments) == [(0, 8, 8), (8, 12, 4)]
    assert [segment.start_time for segment in segments] == [
        START,
        START + datetime.timedelta(seconds=10),
    ]

    stamps = np.array(times, dtype="datetime64[ns]")
    assert _summary(wfdb.split_segments(stamps, fs=4, max_gap=1)) == _summary(segments)


def test_daylight_saving_change():
    """Times with a time zone are compared in UTC, and keep their zone."""
    zoneinfo = pytest.importorskip("zoneinfo")
    try:
        new_york = zoneinfo.ZoneInfo("America/New_York")
    except zoneinfo.ZoneInfoNotFoundError:
        pytest.skip("No time zone database")
    # The clocks go back at 02:00, so 01:00:00 follows 01:59:59.
    times = [
        datetime.datetime(2026, 11, 1, 1, 59, 58, tzinfo=new_york),
        datetime.datetime(2026, 11, 1, 1, 59, 59, tzinfo=new_york),
        datetime.datetime(2026, 11, 1, 1, 0, 0, fold=1, tzinfo=new_york),
        datetime.datetime(2026, 11, 1, 1, 0, 1, fold=1, tzinfo=new_york),
    ]
    (segment,) = wfdb.split_segments(times, fs=1)
    assert segment.n_frames == 4
    assert segment.start_time == times[0]
    assert segment.start_time.tzinfo is new_york


def test_time_zones_cannot_be_mixed():
    """Times must all have a time zone, or all have none."""
    times = [START, START.replace(second=1, tzinfo=datetime.UTC)]
    with pytest.raises(ValueError, match="time zone"):
        wfdb.split_segments(times, fs=1)


def test_clock_drift_does_not_build_up():
    """A sample clock that runs slightly fast still gives consecutive frames."""
    times = np.arange(100_000) / 250.01
    (segment,) = wfdb.split_segments(times, fs=250, max_gap=1)
    assert segment.n_frames == 100_000


def test_jitter():
    """Intervals within half a frame of one frame are consecutive frames."""
    rng = np.random.default_rng(0)
    times = np.arange(1000) / 100 + rng.uniform(-0.002, 0.002, 1000)
    (segment,) = wfdb.split_segments(times, fs=100)
    np.testing.assert_array_equal(segment.frames, np.arange(1000))


def test_sequence_half_frame_boundaries_are_exact():
    """Sequence numbers are exact, so one tick short of half a frame is too close."""
    with pytest.raises(ValueError, match="less than half a frame apart"):
        wfdb.split_segments(
            np.zeros(2), fs=1000, sequence=[0, 499_999], sequence_fs=10**9
        )
    _, second = wfdb.split_segments(
        np.zeros(3), fs=1000, sequence=[0, 1_000_000, 3_499_999], sequence_fs=10**9
    )
    assert second.gap_frames == 1


def test_half_frame_boundaries():
    """Half-frame intervals behave the same at any magnitude of times."""
    # In floating point, [2.001, 2.002] at 500 Hz is 0.49999999999994493
    # frames and [2.002, 2.005] is 1.5000000000000568 frames, while the
    # same intervals from zero are exactly 0.5 and 1.5 frames.
    for fs in (10, 125, 250, 500, 1000):
        for offset in (0.0, 2.001, 100.001, 3600.001, 86400.001):
            (segment,) = wfdb.split_segments([offset, offset + 0.5 / fs], fs=fs)
            assert segment.n_frames == 2
            (segment,) = wfdb.split_segments([offset, offset + 1.5 / fs], fs=fs)
            assert segment.n_frames == 2
            _, second = wfdb.split_segments([offset, offset + 2.5 / fs], fs=fs)
            assert second.gap_frames == 2
    # Intervals clearly inside or outside the boundary keep their meaning.
    with pytest.raises(ValueError, match="less than half a frame apart"):
        wfdb.split_segments([0.0, 0.499 / 500], fs=500)
    _, second = wfdb.split_segments([0.0, 1.501 / 500], fs=500)
    assert second.gap_frames == 1


@pytest.mark.parametrize(
    ("times", "message"),
    [
        ([0.0, 0.2, 0.1], "sample 2 is not after sample 1"),
        ([0.0, 0.1, 0.1], "sample 2 is not after sample 1"),
        ([0.0, 0.1, 0.13], "Samples 1 and 2 are less than half a frame apart"),
    ],
)
def test_bad_times(times, message):
    """Times that go backwards, repeat or are too close are errors."""
    with pytest.raises(ValueError, match=message):
        wfdb.split_segments(times, fs=10)


@pytest.mark.parametrize(
    "duration",
    [datetime.timedelta(seconds=1), np.timedelta64(1_000_000_000, "ns")],
)
def test_max_duration(duration):
    """A segment longer than max_duration is split."""
    segments = wfdb.split_segments(np.arange(25) / 10, fs=10, max_duration=duration)
    assert _summary(segments) == [(0, 10, 10), (10, 20, 10), (20, 25, 5)]
    assert [segment.start_time for segment in segments] == [0.0, 1.0, 2.0]


def test_large_max_duration():
    """A duration longer than the record need not fit in an int64 frame count."""
    duration = np.timedelta64(2**63 - 1, "s")
    segments = wfdb.split_segments([0, 0.1], fs=10, max_duration=duration)
    assert _summary(segments) == [(0, 2, 2)]


def test_max_duration_includes_filled_gaps():
    """Filled gaps count towards a segment's duration."""
    times = np.r_[np.arange(5), np.arange(8, 15)] / 10
    segments = wfdb.split_segments(times, fs=10, max_gap=1, max_duration=1)
    assert _summary(segments) == [(0, 7, 10), (7, 12, 5)]


def test_duration_splits_follow_each_other():
    """Segments split at max_duration continue the frame count."""
    times = [START + datetime.timedelta(seconds=i / 10.01) for i in range(1000)]
    segments = wfdb.split_segments(times, fs=10, max_duration=10)

    assert [segment.frame for segment in segments] == list(range(0, 1000, 100))
    assert {segment.n_frames for segment in segments} == {100}
    # Each start time is the time of the segment's first frame, which drifts
    # from the time of its first sample.
    for segment in segments:
        assert segment.start_time == START + datetime.timedelta(
            seconds=segment.frame / 10
        )
    assert segments[-1].start_time != times[segments[-1].start]


def test_channel_changes_follow_each_other():
    """A segment that starts where the channels change continues the count."""
    times = np.arange(1000) / 10.01
    present = np.ones((1000, 2), dtype=bool)
    present[600:, 1] = False
    first, second = wfdb.split_segments(times, fs=10, channels_present=present)
    assert (second.frame, second.start_time) == (600, 60.0)


def test_count_restarts_after_a_gap():
    """After a gap, frames are counted from the time of the next sample."""
    times = np.r_[np.arange(10_000) / 10.01, 10_000 / 10.01 + 60 + np.arange(10)]
    first, second = wfdb.split_segments(times, fs=10, max_gap=1)
    assert first.n_frames == 10_000
    assert second.frame == int(np.floor(times[10_000] * 10 + 0.5))
    assert second.frame < 10_000 + 600


def test_count_never_goes_back_after_a_gap():
    """A gap shorter than the drift before it leaves no gap in the count."""
    times = np.r_[np.arange(10_000) / 10.5, 10_000 / 10.5 + 3 + np.arange(10)]
    first, second = wfdb.split_segments(times, fs=10, max_gap=1)
    assert second.frame == first.n_frames == 10_000


def test_segments_can_be_written_in_order(tmp_path):
    """Each segment goes where the writer expects it, despite clock drift."""
    times = [START + datetime.timedelta(seconds=i / 10.01) for i in range(1000)]
    times += [times[-1] + datetime.timedelta(seconds=30 + i / 10) for i in range(50)]
    values = np.arange(len(times), dtype=float)[:, None]
    segments = wfdb.split_segments(times, fs=10, max_gap=5, max_duration=10)

    with wfdb.SegmentedRecordWriter(tmp_path / "rec", fs=10, formats="16") as writer:
        for segment in segments:
            writer.add(
                segment.fill(values),
                start=segment.start_time,
                channel_names=["x"],
                units=["mV"],
            )

    record = wfdb.read_record(tmp_path / "rec", layout="uniform").signals.values
    for segment in segments:
        frames = segment.frame + segment.frames
        np.testing.assert_allclose(
            record[frames, 0], values[segment.samples, 0], atol=0.05
        )
    assert wfdb.check_record(str(tmp_path / "rec")) == []


def test_channels_present():
    """A change in the channels starts a segment."""
    present = np.array([[True, False]] * 4 + [[True, True]] * 3 + [[True, False]] * 2)
    segments = wfdb.split_segments(np.arange(9) / 10, fs=10, channels_present=present)
    assert _summary(segments) == [(0, 4, 4), (4, 7, 3), (7, 9, 2)]


@pytest.mark.parametrize(
    ("max_gap", "expected"),
    [(None, [(0, 3, 3), (5, 8, 3)]), (1, [(0, 8, 8)])],
)
def test_samples_without_channels_are_gaps(max_gap, expected):
    """Samples without any channel are left out, as gaps."""
    present = np.ones((8, 1), dtype=bool)
    present[3:5] = False
    segments = wfdb.split_segments(
        np.arange(8) / 10, fs=10, max_gap=max_gap, channels_present=present
    )
    assert _summary(segments) == expected
    if max_gap is not None:
        np.testing.assert_array_equal(segments[0].samples, [0, 1, 2, 5, 6, 7])
        filled = segments[0].fill(np.arange(8.0))
        np.testing.assert_array_equal(filled, [0, 1, 2, np.nan, np.nan, 5, 6, 7])


@pytest.mark.parametrize(
    ("times", "max_gap"),
    [
        ([0, 0.013, 0.020, 0.027, 0.040], None),  # 1.4 frames between kept samples
        ([0, 0.012, 0.020, 0.028, 0.040], 0.008),  # 6 ms measured, 10 ms minimum
    ],
)
def test_jitter_cannot_hide_an_empty_row(times, max_gap):
    """The empty row leaves a full frame even when the clock suggests less."""
    present = np.ones((5, 2), dtype=bool)
    present[2] = False
    first, second = wfdb.split_segments(
        times, fs=100, channels_present=present, max_gap=max_gap
    )
    assert (first.n_frames, second.frame, second.reason) == (2, 3, "gap")
    assert second.gap_frames == 1
    assert second.gap_seconds == pytest.approx(0.01)


def test_fill_preserves_empty_rows_and_longer_gaps():
    """The first gap has two empty rows. The second also has missing timestamps."""
    times = [0, 0.007, 0.014, 0.021, 0.031, 0.061]
    present = np.array([[True], [False], [False], [True], [False], [True]])
    (segment,) = wfdb.split_segments(
        times, fs=100, channels_present=present, max_gap=0.03
    )
    np.testing.assert_array_equal(
        segment.fill(np.arange(6)), [0, np.nan, np.nan, 3, np.nan, np.nan, np.nan, 5]
    )


def test_empty_row_after_clock_drift():
    """Restarting from the clock must still leave room for the empty row."""
    times = [0, 0.008, 0.016, 0.024, 0.034, 0.044]
    present = np.ones((6, 1), dtype=bool)
    present[4] = False
    first, second = wfdb.split_segments(times, fs=100, channels_present=present)
    assert second.frame == first.n_frames + 1 == 5


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"fs": 0}, "fs must be"),
        ({"fs": 10, "max_duration": 0.05}, "at least one frame"),
        ({"fs": 10, "max_gap": -1}, "max_gap must be"),
        ({"fs": 10, "max_gap": np.timedelta64("NaT", "ns")}, "max_gap"),
        ({"fs": 10, "max_gap": np.timedelta64(1 - 2**63, "s")}, "max_gap must be"),
        ({"fs": 10, "max_duration": np.timedelta64(1, "M")}, "max_duration must be"),
        ({"fs": 10, "channels_present": np.ones((2, 1))}, "one row per sample"),
    ],
)
def test_invalid_options(options, message):
    """Invalid options are errors."""
    with pytest.raises(ValueError, match=message):
        wfdb.split_segments(np.arange(5) / 10, **options)


@pytest.mark.parametrize("times", [[], ["a", "b"], [0.0, np.nan]])
def test_invalid_times(times):
    """Times must be nonempty datetimes or numbers."""
    with pytest.raises(ValueError, match="times must"):
        wfdb.split_segments(times, fs=10)


@pytest.mark.parametrize(("unit", "scale"), [("ns", 10**6), ("us", 10**3), ("ms", 1)])
def test_timedelta64_times(unit, scale):
    """Time differences of any unit are converted to seconds."""
    times = np.array([0, 4, 8]) * scale
    (segment,) = wfdb.split_segments(times.astype(f"timedelta64[{unit}]"), fs=250)
    np.testing.assert_array_equal(segment.frames, [0, 1, 2])
    assert segment.start_time == datetime.timedelta(0)


def test_timedelta64_times_in_seconds():
    """Whole seconds work as well, as they did before."""
    times = np.array([10, 14, 18], dtype="timedelta64[s]")
    (segment,) = wfdb.split_segments(times, fs=0.25)
    np.testing.assert_array_equal(segment.frames, [0, 1, 2])
    assert segment.start_time == datetime.timedelta(seconds=10)


def test_timedelta64_times_in_milliseconds():
    """Four milliseconds at 250 Hz is one frame, not a thousand."""
    times = np.array([0, 4, 8, 20], dtype="timedelta64[ms]")
    first, second = wfdb.split_segments(times, fs=250)
    np.testing.assert_array_equal(first.frames, [0, 1, 2])
    assert second.frame == 5
    assert second.gap_frames == 2
    assert second.start_time == datetime.timedelta(milliseconds=20)


def test_timedelta_objects_match_timedelta64():
    """A list of datetime.timedelta gives the same segments as timedelta64."""
    milliseconds = [1000, 1004, 1008, 1020]
    from_objects = wfdb.split_segments(
        [datetime.timedelta(milliseconds=ms) for ms in milliseconds], fs=250
    )
    from_array = wfdb.split_segments(
        np.array(milliseconds, dtype="timedelta64[ms]"), fs=250
    )
    assert [s.frame for s in from_objects] == [s.frame for s in from_array]
    assert [s.start_time for s in from_objects] == [
        datetime.timedelta(seconds=1),
        datetime.timedelta(seconds=1.02),
    ]
    assert [s.start_time for s in from_array] == [s.start_time for s in from_objects]


def test_timedelta64_times_with_sequence():
    """Sequence numbers set the frames, and the first time sets the origin."""
    times = np.array([1000, 1004, 1008], dtype="timedelta64[ms]")
    (segment,) = wfdb.split_segments(times, fs=250, sequence=[0, 1, 2], sequence_fs=250)
    np.testing.assert_array_equal(segment.frames, [0, 1, 2])
    assert segment.start_time == datetime.timedelta(seconds=1)


@pytest.mark.parametrize("kind", ["timedelta64", "datetime64"])
def test_nanosecond_times_keep_their_precision(kind):
    """Intervals shorter than a microsecond are not rounded away."""
    times = np.array([0, 500, 1000, 2500], dtype=f"{kind}[ns]")
    first, second = wfdb.split_segments(times, fs=2e6)
    np.testing.assert_array_equal(first.frames, [0, 1, 2])
    assert second.frame == 5


def test_timedelta_start_times_with_the_writer(tmp_path):
    """Start times of time differences place segments once added to a start."""
    times = np.array([0, 10, 20, 50, 60], dtype="timedelta64[ms]")
    segments = wfdb.split_segments(times, fs=100)
    record_start = datetime.datetime(2020, 1, 1, 12)
    with wfdb.SegmentedRecordWriter(tmp_path / "rec", fs=100, formats="16") as writer:
        for segment in segments:
            writer.add(
                np.zeros((segment.n_frames, 1)),
                start=record_start + segment.start_time,
                channel_names=["II"],
                units=["mV"],
            )
    assert wfdb.read_header(tmp_path / "rec").n_frames == 7


def test_missing_timedelta64_time():
    times = np.array([0, "NaT", 8], dtype="timedelta64[ms]")
    with pytest.raises(ValueError, match="must not be missing"):
        wfdb.split_segments(times, fs=250)


# --- Sequence numbers ---------------------------------------------------


def test_sequence_matches_times():
    """Sequence numbers that agree with the times give the same segments."""
    times = np.r_[np.arange(10), np.arange(13, 23), np.arange(80, 90)] / 10
    sequence = np.round(times * 1000).astype(int)
    for max_gap in (None, 1):
        expected = wfdb.split_segments(times, fs=10, max_gap=max_gap)
        got = wfdb.split_segments(
            times, fs=10, max_gap=max_gap, sequence=sequence, sequence_fs=1000
        )
        assert _summary(got) == _summary(expected)
        assert [s.start_time for s in got] == [s.start_time for s in expected]
        for a, b in zip(got, expected, strict=True):
            np.testing.assert_array_equal(a.frames, b.frames)


@pytest.mark.parametrize("jump", [-2.0, 0.35, 5.0])
def test_sequence_ignores_clock_adjustments(jump):
    """With sequence numbers, a jump in the times is not a gap."""
    sequence = np.arange(100) * 100
    times = np.arange(100) / 10
    times[50:] += jump
    (segment,) = wfdb.split_segments(times, fs=10, sequence=sequence, sequence_fs=1000)
    assert _summary([segment]) == [(0, 100, 100)]
    np.testing.assert_array_equal(segment.frames, np.arange(100))


def test_sequence_gaps():
    """A jump in the sequence numbers is a gap, even if the times have none."""
    sequence = np.r_[np.arange(10), np.arange(13, 23)] * 4
    times = np.arange(20) / 10
    split = wfdb.split_segments(times, fs=10, sequence=sequence, sequence_fs=40)
    assert _summary(split) == [(0, 10, 10), (10, 20, 10)]
    assert [s.frame for s in split] == [0, 13]
    assert split[1].start_time == pytest.approx(1.3)

    (filled,) = wfdb.split_segments(
        times, fs=10, max_gap=1, sequence=sequence, sequence_fs=40
    )
    assert _summary([filled]) == [(0, 20, 23)]
    assert np.isnan(filled.fill(np.ones(20))[10:13]).all()


@pytest.mark.parametrize(
    "sequence",
    [
        np.array([2**64 - 1, 0], dtype=np.uint64),
        np.array([2**63 - 1, -(2**63)], dtype=np.int64),
    ],
)
def test_sequence_backwards_across_integer_limit(sequence):
    """A counter reset must not look like a one-tick step."""
    with pytest.raises(ValueError, match="sample 1 is not after sample 0"):
        wfdb.split_segments(np.zeros(2), fs=1, sequence=sequence, sequence_fs=1)


def test_sequence_across_signed_limit():
    """Unsigned ticks can cross the signed limit without a reset."""
    sequence = np.array([2**63 - 2, 2**63 - 1, 2**63 + 2], dtype=np.uint64)
    first, second = wfdb.split_segments(
        np.zeros(3), fs=1, sequence=sequence, sequence_fs=1
    )
    assert first.n_frames == 2
    assert second.frame == 4
    assert second.gap_frames == 2


def test_sequence_span_too_large():
    """The relative tick offset must fit in a signed 64-bit integer."""
    sequence = np.array([0, 2**62, 2**63], dtype=np.uint64)
    with pytest.raises(ValueError, match="too many ticks"):
        wfdb.split_segments(np.zeros(3), fs=1, sequence=sequence, sequence_fs=1)


def test_sequence_with_uneven_ticks():
    """Frames that are not a whole number of ticks are rounded."""
    sequence = np.round(np.arange(300) * 1000 / 300).astype(int)
    (segment,) = wfdb.split_segments(
        np.zeros(300), fs=300, sequence=sequence, sequence_fs=1000
    )
    np.testing.assert_array_equal(segment.frames, np.arange(300))


@pytest.mark.parametrize(
    ("fs", "sequence_fs"), [(np.float32(360), 1000), (360, np.float32(1000))]
)
def test_sequence_after_long_gap(fs, sequence_fs):
    # Three consecutive frames starting two frames after the ten-hour mark.
    # A float32 tick-to-frame ratio puts the first two in the same frame.
    _, segment = wfdb.split_segments(
        [START] * 4,
        fs=fs,
        sequence=[0, 36_000_006, 36_000_008, 36_000_011],
        sequence_fs=sequence_fs,
    )
    assert segment.frame == 12_960_002
    assert segment.gap_frames == 12_960_001
    np.testing.assert_array_equal(segment.frames, [0, 1, 2])
    assert segment.start_time == START + datetime.timedelta(hours=10, microseconds=5556)


def test_sequence_half_frame():
    # 90 ms at 350 Hz is exactly 31.5 frames. Multiplying by the rounded
    # ratio 0.35 gives 31.499999999999996 instead.
    sequence = 2**60 + np.array([0, 90], dtype=np.int64)
    _, segment = wfdb.split_segments(
        np.zeros(2), fs=350, sequence=sequence, sequence_fs=1000
    )
    assert segment.frame == 32


def test_sequence_with_channels_and_duration():
    """Channel changes and max_duration split segments as with times."""
    present = np.array([[True]] * 6 + [[False]] * 2 + [[True]] * 6)
    segments = wfdb.split_segments(
        np.zeros(14),
        fs=10,
        max_duration=0.4,
        channels_present=present,
        sequence=np.arange(14) * 100,
        sequence_fs=1000,
    )
    assert _summary(segments) == [(0, 4, 4), (4, 6, 2), (8, 12, 4), (12, 14, 2)]
    assert [s.frame for s in segments] == [0, 4, 8, 12]


def test_sequence_segments_can_be_written_in_order(tmp_path):
    """Segments found from sequence numbers go where the writer expects."""
    sequence = np.r_[np.arange(500), np.arange(530, 1000)] * 8
    times = [START + datetime.timedelta(seconds=i / 125) for i in range(970)]
    # The clock is set back 3 seconds part way through.
    times[700:] = [time - datetime.timedelta(seconds=3) for time in times[700:]]
    values = np.arange(len(times), dtype=float)[:, None]
    segments = wfdb.split_segments(
        times, fs=125, sequence=sequence, sequence_fs=1000, max_duration=2
    )

    with wfdb.SegmentedRecordWriter(tmp_path / "rec", fs=125, formats="16") as writer:
        for segment in segments:
            writer.add(
                segment.fill(values),
                start=segment.start_time,
                channel_names=["x"],
                units=["mV"],
            )

    record = wfdb.read_record(tmp_path / "rec", layout="uniform").signals.values
    assert len(record) == 1000
    assert np.isnan(record[500:530, 0]).all()
    for segment in segments:
        frames = segment.frame + segment.frames
        np.testing.assert_allclose(
            record[frames, 0], values[segment.samples, 0], atol=0.05
        )


@pytest.mark.parametrize(
    ("sequence", "message"),
    [
        ([0, 100, 100, 200], "sequence numbers must be increasing"),
        ([0, 100, 120, 200], "less than half a frame apart"),
        ([0, 100, 200], "one integer for each sample"),
        ([0.0, 100.0, 200.0, 300.0], "one integer for each sample"),
    ],
)
def test_invalid_sequence(sequence, message):
    """Sequence numbers must increase by at least half a frame."""
    with pytest.raises(ValueError, match=message):
        wfdb.split_segments(np.zeros(4), fs=10, sequence=sequence, sequence_fs=1000)


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"sequence_fs": 1000}, "only used with sequence"),
        ({"sequence": np.arange(4)}, "sequence_fs must be"),
        ({"sequence": np.arange(4), "sequence_fs": 0}, "sequence_fs must be"),
    ],
)
def test_invalid_sequence_options(options, message):
    """sequence and sequence_fs go together."""
    with pytest.raises(ValueError, match=message):
        wfdb.split_segments(np.arange(4) / 10, fs=10, **options)


# --- Segment start reasons and gap sizes --------------------------------


def test_segment_reasons_and_gap_metadata():
    """Each segment records why it starts, with gap size only after a gap."""
    times = np.r_[np.arange(6), np.arange(9, 15)] / 10
    present = np.array([[True, False]] * 3 + [[True, True]] * 9)
    segments = wfdb.split_segments(
        times, fs=10, max_duration=0.4, channels_present=present
    )

    assert [s.reason for s in segments] == [
        "start",
        "channels",
        "gap",
        "max_duration",
    ]
    assert [s.gap_frames for s in segments] == [None, None, 3, None]
    assert segments[0].gap_seconds is None
    assert segments[1].gap_seconds is None
    assert segments[2].gap_seconds == pytest.approx(0.3)
    assert segments[3].gap_seconds is None


def test_gap_size_with_datetime_hour_jump():
    """A one-hour jump in datetimes reports a 3600 s gap."""
    times = [START + datetime.timedelta(seconds=i / 4) for i in range(4)]
    times += [START + datetime.timedelta(seconds=3601 + i / 4) for i in range(4)]
    first, second = wfdb.split_segments(times, fs=4)

    assert first.reason == "start"
    assert (first.gap_frames, first.gap_seconds) == (None, None)
    assert second.reason == "gap"
    assert second.gap_frames == 14400
    assert second.gap_seconds == pytest.approx(3600.0)


def test_gap_size_under_clock_drift():
    """gap_frames and gap_seconds reflect the measured gap despite prior drift."""
    times = np.r_[np.arange(10_000) / 10.5, 10_000 / 10.5 + 3 + np.arange(10) / 10]
    first, second = wfdb.split_segments(times, fs=10, max_gap=1)

    assert second.frame == first.n_frames == 10_000
    assert second.reason == "gap"
    assert second.gap_frames == 30
    assert second.gap_seconds == pytest.approx(1 / 10.5 + 3 - 1 / 10)


def test_gap_size_from_sequence_ignores_time_jumps():
    """With sequence numbers, gap size comes from sequence numbers, not times."""
    sequence = np.r_[np.arange(10), np.arange(13, 23)] * 4
    times = np.arange(20) / 10
    times[10:] += 3600.0
    first, second = wfdb.split_segments(times, fs=10, sequence=sequence, sequence_fs=40)

    assert first.reason == "start"
    assert (first.gap_frames, first.gap_seconds) == (None, None)
    assert second.reason == "gap"
    assert second.gap_frames == 3
    assert second.gap_seconds == pytest.approx(0.3)


def test_gap_takes_precedence_over_channel_change():
    """When a gap and channel change coincide, reason is gap with gap size."""
    times = np.r_[np.arange(5), np.arange(8, 13)] / 10
    present = np.array([[True, False]] * 5 + [[True, True]] * 5)
    first, second = wfdb.split_segments(times, fs=10, channels_present=present)

    assert first.reason == "start"
    assert second.reason == "gap"
    assert second.gap_frames == 3
    assert second.gap_seconds == pytest.approx(0.3)


def test_dropped_channels_gap_reason():
    """Dropped all-False samples produce a gap reason when split, none when filled."""
    present = np.ones((8, 1), dtype=bool)
    present[3:5] = False
    times = np.arange(8) / 10

    first, second = wfdb.split_segments(times, fs=10, channels_present=present)
    assert first.reason == "start"
    assert second.reason == "gap"
    assert second.gap_frames == 2
    assert second.gap_seconds == pytest.approx(0.2)

    (filled,) = wfdb.split_segments(times, fs=10, max_gap=1, channels_present=present)
    assert filled.reason == "start"
    assert (filled.gap_frames, filled.gap_seconds) == (None, None)


def test_filled_gap_followed_by_max_duration_split():
    """A max_duration split after a filled gap reports max_duration with no gap."""
    times = np.r_[np.arange(5), np.arange(8, 15)] / 10
    first, second = wfdb.split_segments(times, fs=10, max_gap=1, max_duration=1)

    assert first.reason == "start"
    assert (first.gap_frames, first.gap_seconds) == (None, None)
    assert second.reason == "max_duration"
    assert (second.gap_frames, second.gap_seconds) == (None, None)


def test_channel_change_at_fillable_gap_reports_gap():
    """A channel split coinciding with a fillable max_gap reports the gap."""
    times = np.r_[np.arange(5), np.arange(8, 13)] / 10
    present = np.array([[True, False]] * 5 + [[True, True]] * 5)
    first, second = wfdb.split_segments(
        times, fs=10, channels_present=present, max_gap=1
    )

    assert first.reason == "start"
    assert (first.gap_frames, first.gap_seconds) == (None, None)
    assert second.reason == "channels"
    assert second.frame == 8
    assert second.gap_frames == 3
    assert second.gap_seconds == pytest.approx(0.3)


def test_max_duration_split_at_fillable_gap_reports_gap():
    """A max_duration cut at a fillable max_gap still reports the gap."""
    times = np.r_[np.arange(5), np.arange(8, 13)] / 10
    first, second = wfdb.split_segments(times, fs=10, max_gap=1, max_duration=0.5)

    assert first.reason == "start"
    assert (first.gap_frames, first.gap_seconds) == (None, None)
    assert second.reason == "max_duration"
    assert second.frame == 8
    assert second.gap_frames == 3
    assert second.gap_seconds == pytest.approx(0.3)


def test_sequence_channel_change_at_fillable_gap_reports_gap():
    """With sequence numbers, a channel split at a fillable gap reports it."""
    times = np.zeros(10)
    sequence = np.r_[np.arange(5), np.arange(8, 13)]
    present = np.array([[True, False]] * 5 + [[True, True]] * 5)
    first, second = wfdb.split_segments(
        times,
        fs=10,
        sequence=sequence,
        sequence_fs=10,
        channels_present=present,
        max_gap=1,
    )

    assert first.reason == "start"
    assert (first.gap_frames, first.gap_seconds) == (None, None)
    assert second.reason == "channels"
    assert second.frame == 8
    assert second.gap_frames == 3
    assert second.gap_seconds == pytest.approx(0.3)


# --- Caller-supplied breaks ---------------------------------------------


def test_breaks_split_samples():
    """breaks accepts a list or bool array and splits where entries are True."""
    times = np.arange(10) / 10
    mask = [False] * 10
    mask[3] = True
    mask[7] = True

    from_list = wfdb.split_segments(times, fs=10, breaks=mask)
    from_array = wfdb.split_segments(times, fs=10, breaks=np.array(mask, dtype=bool))

    assert _summary(from_list) == [(0, 3, 3), (3, 7, 4), (7, 10, 3)]
    assert [s.frame for s in from_list] == [0, 3, 7]
    assert [s.start_time for s in from_list] == [0.0, 0.3, 0.7]
    assert [s.reason for s in from_list] == ["start", "break", "break"]
    assert [(s.gap_frames, s.gap_seconds) for s in from_list] == [(None, None)] * 3
    assert _summary(from_array) == _summary(from_list)
    assert [s.reason for s in from_array] == ["start", "break", "break"]


def test_breaks_at_start_and_all_false():
    """All-False breaks and a break at sample 0 match breaks=None."""
    times = np.arange(10) / 10
    expected = wfdb.split_segments(times, fs=10)
    all_false = wfdb.split_segments(times, fs=10, breaks=np.zeros(10, dtype=bool))
    at_start = np.zeros(10, dtype=bool)
    at_start[0] = True
    got_start = wfdb.split_segments(times, fs=10, breaks=at_start)

    assert _summary(all_false) == _summary(expected)
    assert _summary(got_start) == _summary(expected)
    assert [s.reason for s in all_false] == ["start"]
    assert [s.reason for s in got_start] == ["start"]
    assert (got_start[0].gap_frames, got_start[0].gap_seconds) == (None, None)


def test_break_at_last_sample():
    """A break at the final sample starts a one-sample segment with reason='break'."""
    times = np.arange(6) / 10
    breaks = np.zeros(6, dtype=bool)
    breaks[-1] = True

    first, second = wfdb.split_segments(times, fs=10, breaks=breaks)
    assert _summary([first, second]) == [(0, 5, 5), (5, 6, 1)]
    assert [first.reason, second.reason] == ["start", "break"]
    assert (second.gap_frames, second.gap_seconds) == (None, None)


def test_breaks_override_max_gap():
    """A break forces a new segment even when the gap is within max_gap."""
    times = np.r_[np.arange(5), np.arange(7, 12)] / 10
    breaks = np.zeros(10, dtype=bool)
    breaks[5] = True

    (filled,) = wfdb.split_segments(times, fs=10, max_gap=1)
    assert _summary([filled]) == [(0, 10, 12)]

    first, second = wfdb.split_segments(times, fs=10, max_gap=1, breaks=breaks)
    assert _summary([first, second]) == [(0, 5, 5), (5, 10, 5)]
    assert second.frame == 7
    assert second.start_time == pytest.approx(0.7)
    assert [first.reason, second.reason] == ["start", "break"]
    assert (first.gap_frames, first.gap_seconds) == (None, None)
    assert second.gap_frames == 2
    assert second.gap_seconds == pytest.approx(0.2)


def test_break_takes_precedence_over_gap_and_channels():
    """A break coinciding with a gap or channel change reports reason='break'."""
    times = np.r_[np.arange(5), np.arange(8, 13)] / 10
    present = np.array([[True, False]] * 5 + [[True, True]] * 5)
    breaks = np.zeros(10, dtype=bool)
    breaks[5] = True

    first, second = wfdb.split_segments(
        times, fs=10, channels_present=present, breaks=breaks
    )
    assert [first.reason, second.reason] == ["start", "break"]
    assert second.gap_frames == 3
    assert second.gap_seconds == pytest.approx(0.3)

    # Channel change only (no gap) with break at the same sample.
    contig = np.arange(10) / 10
    first_c, second_c = wfdb.split_segments(
        contig, fs=10, channels_present=present, breaks=breaks
    )
    assert [first_c.reason, second_c.reason] == ["start", "break"]
    assert (second_c.gap_frames, second_c.gap_seconds) == (None, None)


def test_break_at_max_duration_boundary():
    """A break coinciding with max_duration reports reason='break'."""
    times = np.arange(10) / 10
    breaks = np.zeros(10, dtype=bool)
    breaks[5] = True

    first, second = wfdb.split_segments(times, fs=10, max_duration=0.5, breaks=breaks)
    assert _summary([first, second]) == [(0, 5, 5), (5, 10, 5)]
    assert [first.reason, second.reason] == ["start", "break"]
    assert (second.gap_frames, second.gap_seconds) == (None, None)


def test_breaks_restart_frame_count_under_clock_drift():
    """A break restarts frame counting from time, without going backwards."""
    breaks = np.zeros(1000, dtype=bool)
    breaks[500] = True

    # Slow clock: after the break, frame count jumps forward to sample 500's time.
    slow_times = np.arange(1000) / 9.99
    first_slow, second_slow = wfdb.split_segments(slow_times, fs=10, breaks=breaks)
    assert first_slow.n_frames == 500
    assert second_slow.frame == int(np.floor(slow_times[500] * 10 + 0.5))
    assert second_slow.frame >= first_slow.n_frames
    assert [first_slow.reason, second_slow.reason] == ["start", "break"]

    # Fast clock: clamped so the second segment never starts before the first ends.
    fast_times = np.arange(1000) / 10.01
    first_fast, second_fast = wfdb.split_segments(fast_times, fs=10, breaks=breaks)
    assert first_fast.n_frames == 500
    assert second_fast.frame == first_fast.n_frames
    assert [first_fast.reason, second_fast.reason] == ["start", "break"]


def test_breaks_with_sequence_numbers():
    """With sequence numbers, breaks start segments at their sequence frame."""
    sequence = np.r_[np.arange(10), np.arange(12, 22)] * 4
    times = np.arange(20) / 10
    times[10:] += 5.0
    breaks = np.zeros(20, dtype=bool)
    breaks[10] = True

    first, second = wfdb.split_segments(
        times, fs=10, max_gap=1, sequence=sequence, sequence_fs=40, breaks=breaks
    )
    assert _summary([first, second]) == [(0, 10, 10), (10, 20, 10)]
    assert [first.frame, second.frame] == [0, 12]
    assert second.start_time == pytest.approx(1.2)
    assert [first.reason, second.reason] == ["start", "break"]
    assert second.gap_frames == 2
    assert second.gap_seconds == pytest.approx(0.2)


def test_breaks_with_dropped_channels_and_max_duration():
    """Breaks on dropped samples split kept samples; leading breaks are no-ops."""
    present = np.ones((10, 1), dtype=bool)
    present[:2] = False
    present[4:6] = False
    breaks = np.zeros(10, dtype=bool)
    breaks[1] = True  # before first kept sample
    breaks[2] = True  # at first kept sample
    breaks[4] = True  # on dropped sample between kept samples

    segments = wfdb.split_segments(
        np.arange(10) / 10,
        fs=10,
        max_gap=1,
        max_duration=0.3,
        channels_present=present,
        breaks=breaks,
    )
    assert _summary(segments) == [(2, 4, 2), (6, 9, 3), (9, 10, 1)]
    assert [s.frame for s in segments] == [0, 4, 7]
    assert [s.reason for s in segments] == ["start", "break", "max_duration"]
    assert (segments[0].gap_frames, segments[0].gap_seconds) == (None, None)
    assert segments[1].gap_frames == 2
    assert segments[1].gap_seconds == pytest.approx(0.2)
    assert (segments[2].gap_frames, segments[2].gap_seconds) == (None, None)


def test_breaks_segments_can_be_written_in_order(tmp_path):
    """Segments split by caller breaks round-trip cleanly through the writer."""
    times = [START + datetime.timedelta(seconds=i / 10) for i in range(40)]
    values = np.arange(40, dtype=float)[:, None]
    breaks = np.zeros(40, dtype=bool)
    breaks[[12, 27]] = True
    segments = wfdb.split_segments(times, fs=10, breaks=breaks)

    with wfdb.SegmentedRecordWriter(tmp_path / "rec", fs=10, formats="16") as writer:
        for segment in segments:
            writer.add(
                segment.fill(values),
                start=segment.start_time,
                channel_names=["x"],
                units=["mV"],
            )

    record = wfdb.read_record(tmp_path / "rec", layout="uniform").signals.values
    assert len(record) == 40
    np.testing.assert_allclose(record[:, 0], values[:, 0], atol=0.05)
    assert wfdb.check_record(str(tmp_path / "rec")) == []


@pytest.mark.parametrize(
    "breaks",
    [
        [False, True, False],
        np.zeros((4, 1), dtype=bool),
        [0, 1, 0, 0],
        [0.0, 1.0, 0.0, 0.0],
    ],
)
def test_invalid_breaks(breaks):
    """breaks must be a 1D boolean sequence with one value per sample."""
    with pytest.raises(ValueError, match="one bool for each sample"):
        wfdb.split_segments(np.arange(4) / 10, fs=10, breaks=breaks)


@pytest.mark.parametrize("block_size", [1, 3, 4])
@pytest.mark.parametrize("use_sequence", [False, True])
def test_gaps_across_interval_blocks(monkeypatch, block_size, use_sequence):
    """A block boundary must neither skip a gap nor restart the frame count."""
    monkeypatch.setattr("wfdb.io.segment_split._INTERVAL_BLOCK_SIZE", block_size)
    ticks = np.array([0, 1, 2, 3, 6, 7, 8, 9, 14, 15, 16, 17, 18, 19])
    times = ticks / 4
    options = {}
    if use_sequence:
        times[4:] -= 10
        options = dict(sequence=ticks, sequence_fs=4)
    present = np.ones((len(ticks), 2), dtype=bool)
    present[12:, 1] = False

    segments = wfdb.split_segments(
        times, fs=4, max_gap=0.5, channels_present=present, **options
    )

    assert _summary(segments) == [(0, 8, 10), (8, 12, 4), (12, 14, 2)]
    assert [s.reason for s in segments] == ["start", "gap", "channels"]
    assert [s.frame for s in segments] == [0, 14, 18]
    np.testing.assert_array_equal(segments[0].frames, ticks[:8])
    assert (segments[1].gap_frames, segments[1].gap_seconds) == (4, 1.0)
    assert (segments[2].gap_frames, segments[2].gap_seconds) == (None, None)


def test_breaks_outside_kept_range():
    """A break after the last kept sample must not split the last interval."""
    present = np.array([[False], [True], [False], [True], [False]])
    breaks = np.array([True, True, False, False, True])
    segments = wfdb.split_segments(
        np.arange(5), fs=1, max_gap=1, channels_present=present, breaks=breaks
    )
    assert _summary(segments) == [(1, 4, 3)]
    np.testing.assert_array_equal(segments[0].samples, [1, 3])
    np.testing.assert_array_equal(segments[0].frames, [0, 2])
