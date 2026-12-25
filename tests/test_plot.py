import shutil
import warnings

import numpy as np
import pytest

import wfdb
from wfdb.plot import plot

plt = pytest.importorskip("matplotlib.pyplot")


def assert_axes_match_signal(axes, signal, t_divisor=1):
    """Check that axis limits are reasonable for plotting a signal array.

    Parameters
    ----------
    axes : matplotlib.axes.Axes
        An Axes object.
    signal : numpy.ndarray
        A one-dimensional array of sample values.
    t_divisor : float, optional
        The intended plotting resolution (number of samples of `signal`
        per unit of the X axis.)

    """
    xmin, xmax = axes.get_xlim()
    tmin = 0
    tmax = (len(signal) - 1) / t_divisor
    # The range from tmin to tmax should fit within the plot.
    assert xmin <= tmin, f"X range is [{xmin}, {xmax}]; expected [{tmin}, {tmax}]"
    assert xmax >= tmax, f"X range is [{xmin}, {xmax}]; expected [{tmin}, {tmax}]"
    # The padding on left and right sides should be approximately equal.
    assert abs(xmin - tmin - (tmax - xmax)) <= (tmax - tmin) / 10 + 1 / t_divisor, (
        f"X range is [{xmin}, {xmax}]; expected [{tmin}, {tmax}]"
    )

    ymin, ymax = axes.get_ylim()
    vmin = np.nanmin(signal)
    vmax = np.nanmax(signal)
    # The range from vmin to vmax should fit within the plot.
    assert ymin <= vmin, f"Y range is [{ymin}, {ymax}]; expected [{vmin}, {vmax}]"
    assert ymax >= vmax, f"Y range is [{ymin}, {ymax}]; expected [{vmin}, {vmax}]"
    # The padding on top and bottom should be approximately equal.
    assert abs(ymin - vmin - (vmax - ymax)) <= (vmax - vmin) / 10, (
        f"Y range is [{ymin}, {ymax}]; expected [{vmin}, {vmax}]"
    )


class TestPlotWfdb:
    """Tests for the wfdb.plot_wfdb function"""

    def test_physical_smooth(self):
        """Plot a record with physical, single-frequency data"""
        record = wfdb.rdrecord(
            "sample-data/100",
            sampto=1000,
            physical=True,
            smooth_frames=True,
        )
        assert record.p_signal is not None

        annotation = wfdb.rdann("sample-data/100", "atr", sampto=1000)

        fig = wfdb.plot_wfdb(
            record,
            annotation,
            time_units="samples",
            ecg_grids="all",
            return_fig=True,
        )
        plt.close(fig)

        assert len(fig.axes) == record.n_sig
        for ch in range(record.n_sig):
            assert_axes_match_signal(fig.axes[ch], record.p_signal[:, ch])

    def test_digital_smooth(self):
        """Plot a record with digital, single-frequency data"""
        record = wfdb.rdrecord(
            "sample-data/drive02",
            sampto=1000,
            physical=False,
            smooth_frames=True,
        )
        assert record.d_signal is not None

        fig = wfdb.plot_wfdb(record, time_units="seconds", return_fig=True)
        plt.close(fig)

        assert len(fig.axes) == record.n_sig
        for ch in range(record.n_sig):
            assert_axes_match_signal(fig.axes[ch], record.d_signal[:, ch], record.fs)

    def test_physical_multifrequency(self):
        """Plot a record with physical, multi-frequency data"""
        record = wfdb.rdrecord(
            "sample-data/wave_4",
            sampto=10,
            physical=True,
            smooth_frames=False,
        )
        assert record.e_p_signal is not None

        fig = wfdb.plot_wfdb(record, time_units="seconds", return_fig=True)
        plt.close(fig)

        assert len(fig.axes) == record.n_sig
        for ch in range(record.n_sig):
            assert_axes_match_signal(
                fig.axes[ch],
                record.e_p_signal[ch],
                record.fs * record.samps_per_frame[ch],
            )

    def test_digital_multifrequency(self):
        """Plot a record with digital, multi-frequency data"""
        record = wfdb.rdrecord(
            "sample-data/multi-segment/041s/041s",
            sampto=1000,
            physical=False,
            smooth_frames=False,
        )
        assert record.e_d_signal is not None

        fig = wfdb.plot_wfdb(record, time_units="seconds", return_fig=True)
        plt.close(fig)

        assert len(fig.axes) == record.n_sig
        for ch in range(record.n_sig):
            assert_axes_match_signal(
                fig.axes[ch],
                record.e_d_signal[ch],
                record.fs * record.samps_per_frame[ch],
            )


def test_record_data_plot_with_annotations():
    """RecordData plots its selected values and optional annotations."""
    record = wfdb.read_record("sample-data/100", layout="uniform", stop=1000)
    annotation = wfdb.read_annotations("sample-data/100.atr", stop=1000)

    fig = record.plot(annotation=annotation, plot_sym=True, return_fig=True)
    plt.close(fig)

    assert len(fig.axes) == 2
    np.testing.assert_array_equal(
        fig.axes[0].lines[0].get_ydata(), record.signals.values[:, 0]
    )
    assert fig.axes[0].get_ylabel() == "MLII/mV"


def test_plot_wfdb_accepts_record_data_directly():
    """The existing plotting function also accepts the modern read result."""
    record = wfdb.read_record(
        "sample-data/100", kind="digital", layout="uniform", stop=100
    )

    fig = wfdb.plot_wfdb(record, return_fig=True)
    plt.close(fig)

    assert len(fig.axes) == 2
    np.testing.assert_array_equal(
        fig.axes[0].lines[0].get_ydata(), record.signals.values[:, 0]
    )
    assert fig.axes[0].get_ylabel() == "MLII/adu"


def test_record_data_plot_expanded_sample_frequencies():
    """Expanded channels use their own samples-per-frame frequencies."""
    record = wfdb.read_record("sample-data/test01_00s_frame", layout="expanded", stop=4)

    fig = record.plot(time_units="seconds", return_fig=True)
    plt.close(fig)

    assert len(fig.axes) == 3
    for index, values in enumerate(record.signals.values):
        np.testing.assert_array_equal(fig.axes[index].lines[0].get_ydata(), values)
        expected = np.arange(len(values)) / (
            record.metadata.fs * record.signals.samples_per_frame[index]
        )
        np.testing.assert_allclose(fig.axes[index].lines[0].get_xdata(), expected)


@pytest.mark.parametrize("layout", ["uniform", "expanded"])
def test_record_data_plot_keeps_masked_samples_as_gaps(tmp_path, layout):
    """Digital gaps plot as missing, including in markerless format 8."""
    shutil.copy("sample-data/binformats.d0", tmp_path / "part.dat")
    (tmp_path / "part.hea").write_text(
        "part 1 200 8\npart.dat 8 200/mV 12 0 -2047 -31143 0 I\n"
    )
    (tmp_path / "multi.hea").write_text("multi/2 1 200 12\npart 8\n~ 4\n")
    record = wfdb.read_record(tmp_path / "multi", kind="digital", layout=layout)
    values = record.signals.values if layout == "uniform" else record.signals.values[0]

    fig = record.plot(return_fig=True)
    plt.close(fig)

    yvalues = fig.axes[0].lines[0].get_ydata()
    np.testing.assert_array_equal(np.isnan(yvalues), np.ma.getmaskarray(values).ravel())
    assert values.dtype.kind == "i"


def test_segmented_plot_keeps_master_positions_and_boundaries():
    """One figure shows both selected segments at their original positions."""
    parts = wfdb.read_segments(
        "sample-data/multi-segment/fixed1/v102s",
        layout="uniform",
        start=74996,
        stop=75004,
        channels=[3, 0],
    )

    fig = parts.plot(return_fig=True)
    plt.close(fig)

    assert len(fig.axes) == 2
    for axis in fig.axes:
        assert len(axis.lines) == 3  # two data segments and one boundary
        np.testing.assert_array_equal(
            axis.lines[0].get_xdata(), np.arange(74996, 75000)
        )
        np.testing.assert_array_equal(
            axis.lines[1].get_xdata(), np.arange(75000, 75004)
        )
        assert axis.lines[2].get_xdata()[0] == 75000
        assert axis.get_xlim() == (74996, 75004)


def test_segmented_plot_shows_gaps_and_absent_channels():
    """A gap is shaded, while an absent channel has no invented samples."""
    parts = wfdb.read_segments(
        "sample-data/multi-segment/s25047/s25047-2704-05-04-10-44",
        layout="expanded",
        start=25735,
        stop=25750,
        channel_names=["ABP", "II"],
    )

    fig = parts.plot(time_units="seconds", return_fig=True)
    plt.close(fig)

    assert len(fig.axes) == 2
    assert all(len(axis.patches) == 1 for axis in fig.axes)
    assert len(fig.axes[0].lines) == 1  # boundary only; ABP is absent
    assert len(fig.axes[1].lines) == 2
    expected = np.arange(25740, 25750) / parts.source_header.fs
    np.testing.assert_allclose(fig.axes[1].lines[0].get_xdata(), expected)


def test_segmented_plot_zero_channel_digital_segments_use_adu():
    """A selected channel absent from every segment still has digital units."""
    parts = wfdb.read_segments(
        "sample-data/multi-segment/s25047/s25047-2704-05-04-10-44",
        kind="digital",
        layout="uniform",
        stop=60000,
        channel_names=["ABP"],
    )
    assert parts.segments
    assert any(segment.data is not None for segment in parts.segments)
    assert all(
        segment.data.metadata.n_signals == 0
        for segment in parts.segments
        if segment.data is not None
    )

    fig = parts.plot(return_fig=True)
    plt.close(fig)

    assert fig.axes[0].get_ylabel() == "ABP/adu"


def test_segmented_plot_expanded_samples_use_frame_positions():
    """Four samples per frame occupy quarter-frame positions on the plot."""
    parts = wfdb.read_segments(
        "sample-data/multi-segment/041s/041s",
        layout="expanded",
        stop=4,
        channels=[0],
    )

    fig = parts.plot(return_fig=True)
    plt.close(fig)

    np.testing.assert_allclose(fig.axes[0].lines[0].get_xdata(), np.arange(16) / 4)
    np.testing.assert_array_equal(
        fig.axes[0].lines[0].get_ydata(), parts.segments[0].data.signals.values[0]
    )


def test_segmented_plot_keeps_digital_masked_samples_as_gaps(tmp_path):
    """Plotting segments does not turn missing digital values into markers."""
    shutil.copy("sample-data/binformats.d0", tmp_path / "part.dat")
    (tmp_path / "part.hea").write_text(
        "part 1 200 8\npart.dat 8 200/mV 12 0 -2047 -31143 0 I\n"
    )
    (tmp_path / "multi.hea").write_text("multi/2 1 200 12\npart 8\n~ 4\n")
    parts = wfdb.read_segments(tmp_path / "multi", kind="digital", layout="uniform")

    fig = parts.plot(return_fig=True)
    plt.close(fig)

    plotted = fig.axes[0].lines[0].get_ydata()
    mask = np.ma.getmaskarray(parts.segments[0].data.signals.values)[:, 0]
    np.testing.assert_array_equal(np.isnan(plotted), mask)


def test_annotations_outside_signal():
    """Plot annotations before and after the signal at zero"""
    signal = np.arange(1, 101, dtype="float64")
    with pytest.warns(UserWarning, match="shift_samps"):
        fig = wfdb.plot_items(
            signal,
            ann_samp=[np.array([-5, 10, 99, 100, 250])],
            ann_sym=[["a", "b", "c", "d", "e"]],
            return_fig=True,
        )
    plt.close(fig)

    y = fig.axes[0].lines[1].get_ydata()
    np.testing.assert_array_equal(y, [0, 11, 100, 0, 0])


def test_annotations_outside_signal_frequencies():
    """Map annotations to the signal frequency before checking the bounds"""
    signal = np.arange(1, 101, dtype="float64")
    with pytest.warns(UserWarning, match="shift_samps"):
        fig = wfdb.plot_items(
            signal,
            ann_samp=[np.array([-1, 0, 199, 200])],
            sampling_freq=180,
            ann_freq=360,
            return_fig=True,
        )
    plt.close(fig)

    y = fig.axes[0].lines[1].get_ydata()
    np.testing.assert_array_equal(y, [0, 1, 100, 0])


def test_annotations_inside_signal_no_warning():
    """Do not warn when all annotations are inside the signal"""
    signal = np.arange(1, 101, dtype="float64")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        fig = wfdb.plot_items(signal, ann_samp=[np.array([0, 50, 99])], return_fig=True)
    plt.close(fig)


def test_plot_items_xlabel():
    fig = wfdb.plot_items(np.zeros((10, 2)), xlabel=["a", "b"], return_fig=True)
    plt.close(fig)
    assert [ax.get_xlabel() for ax in fig.axes] == ["a", "b"]


def test_plot_wfdb_default_axis_labels():
    record = wfdb.rdrecord("sample-data/100", sampto=360)
    fig = wfdb.plot_wfdb(record, return_fig=True)
    plt.close(fig)

    assert [ax.get_ylabel() for ax in fig.axes] == ["MLII/mV", "V5/mV"]
    assert [ax.get_xlabel() for ax in fig.axes] == ["", "time/second"]


def test_plot_wfdb_custom_axis_labels():
    """plot_wfdb passes xlabel and ylabel to plot_items (#276)."""
    record = wfdb.rdrecord("sample-data/100", sampto=360)
    annotation = wfdb.rdann("sample-data/100", "atr", sampto=360)
    fig = wfdb.plot_wfdb(
        record,
        annotation,
        xlabel=["", "Time (s)"],
        ylabel=["Lead II (mV)", "Lead V5 (mV)"],
        return_fig=True,
    )
    plt.close(fig)

    assert [ax.get_ylabel() for ax in fig.axes] == ["Lead II (mV)", "Lead V5 (mV)"]
    assert [ax.get_xlabel() for ax in fig.axes] == ["", "Time (s)"]


def test_plot_wfdb_aux_notes_are_optional_and_aligned():
    """Display only nonempty notes at the associated channel and sample."""
    record = wfdb.rdrecord("sample-data/100", sampto=360)
    annotation = wfdb.Annotation(
        record_name="100",
        extension="atr",
        sample=np.array([36, 72, 108, 144]),
        symbol=["N", "N", "V", "N"],
        chan=np.array([0, 1, 0, 1]),
        aux_note=["First alarm\x00", None, "Second alarm", "\x00"],
        fs=360,
    )

    default = wfdb.plot_wfdb(record, annotation, return_fig=True)
    assert all(not ax.texts for ax in default.axes)
    plt.close(default)

    fig = wfdb.plot_wfdb(
        record, annotation, plot_sym=True, plot_aux=True, return_fig=True
    )
    plt.close(fig)

    assert [text.get_text() for text in fig.axes[0].texts] == [
        "N",
        "V",
        "First alarm",
        "Second alarm",
    ]
    assert [text.get_text() for text in fig.axes[1].texts] == ["N", "N"]
    notes = fig.axes[0].texts[2:]
    assert [text.xy[0] for text in notes] == [0.1, 0.3]
    assert [text.xy[1] for text in notes] == [
        record.p_signal[36, 0],
        record.p_signal[108, 0],
    ]


def test_plot_wfdb_aux_notes_with_sparse_channels():
    """Keep notes with markers when annotation channels have gaps."""
    record = wfdb.rdrecord("sample-data/100", sampto=360)
    annotation = wfdb.Annotation(
        record_name="100",
        extension="atr",
        sample=np.array([36, 72]),
        chan=np.array([0, 3]),
        aux_note=["Lead note", "Extra channel note"],
        fs=360,
    )

    fig = wfdb.plot_wfdb(record, annotation, plot_aux=True, return_fig=True)
    plt.close(fig)

    assert len(fig.axes) == 3
    assert [ax.get_ylabel() for ax in fig.axes] == ["MLII/mV", "V5/mV", "ch_3/NU"]
    assert [text.get_text() for text in fig.axes[0].texts] == ["Lead note"]
    assert not fig.axes[1].texts
    assert [text.get_text() for text in fig.axes[2].texts] == ["Extra channel note"]
    assert fig.axes[2].texts[0].xy == (0.2, 0)


def test_plot_wfdb_annotation_without_chan():
    """Draw annotations without a chan field on channel 0."""
    record = wfdb.read_record("sample-data/100", layout="uniform", stop=360)
    annotation = wfdb.Annotation("100", "qrs", np.array([36, 72]), symbol=["N", "V"])

    fig = wfdb.plot_wfdb(record, annotation, plot_sym=True, return_fig=True)
    plt.close(fig)

    np.testing.assert_allclose(fig.axes[0].lines[1].get_xdata(), [0.1, 0.2])
    assert [text.get_text() for text in fig.axes[0].texts] == ["N", "V"]
    assert len(fig.axes[1].lines) == 1


def test_plot_wfdb_empty_annotation():
    """Plot the signals when the read range holds no annotations."""
    record = wfdb.read_record("sample-data/100", layout="uniform", start=100, stop=300)
    annotation = wfdb.read_annotations("sample-data/100.atr", start=100, stop=300)
    assert annotation.n_annotations == 0

    fig = wfdb.plot_wfdb(record, annotation, plot_sym=True, return_fig=True)
    plt.close(fig)

    assert [len(ax.lines) for ax in fig.axes] == [1, 1]


def test_plot_wfdb_aux_notes_without_signal():
    """Show notes on annotation-only plots without empty middle channels."""
    annotation = wfdb.Annotation(
        record_name="alarms",
        extension="al",
        sample=np.array([10, 20]),
        chan=np.array([0, 2]),
        aux_note=["Alarm one", "Alarm two"],
        fs=100,
    )

    fig = wfdb.plot_wfdb(annotation=annotation, plot_aux=True, return_fig=True)
    plt.close(fig)

    assert len(fig.axes) == 2
    assert [ax.get_ylabel() for ax in fig.axes] == ["ch_0/NU", "ch_2/NU"]
    assert [text.get_text() for ax in fig.axes for text in ax.texts] == [
        "Alarm one",
        "Alarm two",
    ]
    assert [ax.texts[0].xy for ax in fig.axes] == [(0.1, 0), (0.2, 0)]


def test_plot_wfdb_rhythm_note_has_no_nul():
    """Show the bundled MIT-BIH rhythm note without its NUL terminator."""
    annotation = wfdb.rdann("sample-data/100", "atr", sampto=100)

    fig = wfdb.plot_wfdb(annotation=annotation, plot_aux=True, return_fig=True)
    plt.close(fig)

    assert [text.get_text() for text in fig.axes[0].texts] == ["(N"]


class TestPlotInternal:
    """Unit tests for internal wfdb.plot.plot functions"""

    def test_get_plot_dims(self):
        sampfrom = 0
        sampto = 3000
        record = wfdb.rdrecord(
            "sample-data/100", physical=True, sampfrom=sampfrom, sampto=sampto
        )
        ann = wfdb.rdann("sample-data/100", "atr", sampfrom=sampfrom, sampto=sampto)
        sig_len, n_sig, n_annot, n_subplots = plot._get_plot_dims(
            signal=record.p_signal, ann_samp=[ann.sample]
        )

        assert sig_len == sampto - sampfrom
        assert n_sig == record.n_sig
        assert n_annot == 1
        assert n_subplots == record.n_sig

    def test_create_figure_single_subplots(self):
        n_subplots = 1
        fig, axes = plot._create_figure(
            n_subplots, sharex=True, sharey=True, figsize=None
        )
        assert fig is not None
        assert axes is not None
        assert len(axes) == n_subplots

    def test_create_figure_multiple_subplots(self):
        n_subplots = 5
        fig, axes = plot._create_figure(
            n_subplots, sharex=True, sharey=True, figsize=None
        )
        assert fig is not None
        assert axes is not None
        assert len(axes) == n_subplots
