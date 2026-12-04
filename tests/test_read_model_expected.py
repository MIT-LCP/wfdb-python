"""Fixed sample outputs captured from main after the private reader merge."""

import numpy as np
import pytest

import wfdb


def test_named_channel_selection_matches_known_samples():
    """Name selection keeps its order and ignores only the requested unknown."""
    read = wfdb.read_signals(
        "sample-data/100",
        kind="digital",
        layout="uniform",
        stop=4,
        channel_names=["V5", "__missing__"],
        missing_channels="ignore",
    )
    np.testing.assert_array_equal(read.signals.values[:, 0], [1011] * 4)
    assert read.source_selection.channels == (1,)
    assert tuple(channel.name for channel in read.metadata.signals) == ("V5",)


@pytest.mark.parametrize(
    ("kind", "layout", "expected"),
    [
        (
            "digital",
            "uniform",
            [[10, -32, -66], [11, -31, -66], [13, -30, -67]],
        ),
        (
            "digital",
            "expanded",
            [[10, 11, 13], [-8, -57, -6, -56, -6, -55], [-66, -66, -67]],
        ),
        (
            "physical",
            "uniform",
            [[0.1, -0.32, -0.66], [0.11, -0.31, -0.66], [0.13, -0.3, -0.67]],
        ),
        (
            "physical",
            "expanded",
            [
                [0.1, 0.11, 0.13],
                [-0.08, -0.57, -0.06, -0.56, -0.06, -0.55],
                [-0.66, -0.66, -0.67],
            ],
        ),
    ],
)
def test_multifrequency_selected_values(kind, layout, expected):
    """Uniform smoothing and expanded samples retain their known values."""
    read = wfdb.read_signals(
        "sample-data/test01_00s_frame", kind=kind, layout=layout, stop=3
    )
    arrays = read.signals.values
    arrays = arrays if isinstance(arrays, tuple) else (arrays,)
    for actual, reference in zip(
        arrays, expected if layout == "expanded" else [expected]
    ):
        np.testing.assert_allclose(actual, reference, rtol=0, atol=1e-12)
    assert read.metadata.n_frames == 3
    assert tuple(channel.name for channel in read.metadata.signals) == (
        "ECG_1",
        "ECG_2",
        "ECG_3",
    )
    if layout == "expanded":
        assert read.signals.samples_per_frame == (1, 2, 1)


@pytest.mark.parametrize(
    ("path", "options", "expected", "names", "segments"),
    [
        (
            "sample-data/100skew",
            {"start": 10, "stop": 14, "signal_alignment": "raw"},
            [[995, 1007], [994, 1007], [992, 1009], [993, 1010]],
            ("MLII", "V5"),
            (),
        ),
        (
            "sample-data/multi-segment/fixed1/v102s",
            {"start": 74998, "stop": 75002, "channels": [3, 0]},
            [[1395, -177], [1338, -237], [339, -26], [462, -18]],
            ("RESP", "II"),
            ("v102s_1", "v102s_2"),
        ),
    ],
)
@pytest.mark.parametrize("layout", ["uniform", "expanded"])
def test_skew_and_segment_boundary_values(
    path, options, expected, names, segments, layout
):
    """Skew and segment assembly retain their selected sample values."""
    read = wfdb.read_signals(path, kind="digital", layout=layout, **options)
    if layout == "uniform":
        np.testing.assert_array_equal(read.signals.values, expected)
    else:
        for channel, values in enumerate(read.signals.values):
            np.testing.assert_array_equal(values, np.asarray(expected)[:, channel])
    assert read.metadata.n_frames == 4
    assert tuple(channel.name for channel in read.metadata.signals) == names
    assert tuple(segment.name for segment in read.source_segments) == segments
    assert read.source_selection.start == options["start"]
    assert read.source_selection.stop == options["stop"]
    assert read.source_selection.channels == tuple(options.get("channels", range(2)))


@pytest.mark.parametrize("layout", ["uniform", "expanded"])
def test_variable_layout_missing_samples(layout):
    """A selected variable-layout window retains its missing-sample mask."""
    read = wfdb.read_signals(
        "sample-data/multi-segment/s25047/s25047-2704-05-04-10-44",
        kind="digital",
        layout=layout,
        start=0,
        stop=4,
        channel_names=["ABP", "II"],
    )
    arrays = read.signals.values
    arrays = arrays if isinstance(arrays, tuple) else (arrays,)
    assert all(np.ma.getmaskarray(array).all() for array in arrays)
    assert tuple(channel.name for channel in read.metadata.signals) == ("ABP", "II")
    assert read.metadata.n_frames == 4
