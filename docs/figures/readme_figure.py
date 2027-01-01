"""Draw the README figure, in light and dark versions.

The figure shows heart rate and blood pressure during head-up tilts, from
record 12726 of the Physiologic Response to Changes in Posture database on
PhysioNet (https://physionet.org/content/prcp/), which is in ``sample-data``.
Run it from the root of the repository, with the ``plot`` extra installed:

    uv run --extra plot python docs/figures/readme_figure.py
"""

from pathlib import Path

import numpy as np
from matplotlib import rc_context
from matplotlib.figure import Figure

import wfdb
from wfdb import processing

OUTPUT = Path(__file__).parent
THEMES = {
    "light": {
        "surface": "#ffffff",
        "text": "#191919",
        "muted": "#666666",
        "grid": "#e6e6e6",
        "band": "#efefef",
        "ecg": "#257de0",
        "systolic": "#f47230",
        "diastolic": "#00b894",
    },
    "dark": {
        "surface": "#0d1117",
        "text": "#efefef",
        "muted": "#9c9c9c",
        "grid": "#2a2f36",
        "band": "#1f252d",
        "ecg": "#338ced",
        "systolic": "#e76624",
        "diastolic": "#00a888",
    },
}
# Short windows to show in full, in seconds from the start of the record
WINDOWS = {"A": ("Supine", 250.0), "B": ("Tilted to 75°", 450.0)}
WINDOW_LENGTH = 5.0


def running_median(values, width=15):
    """Smooth beat-to-beat values with a running median."""
    padded = np.pad(values, width // 2, mode="edge")
    windows = np.lib.stride_tricks.sliding_window_view(padded, width)
    return np.median(windows, axis=1)


def load():
    """Read the record, detect its beats and measure each beat."""
    record = wfdb.read_record("sample-data/12726", layout="uniform", channels=[0, 1, 2])
    events = wfdb.read_annotations("sample-data/12726.anI")
    fs = record.metadata.fs
    abp, ecg, angle = (record.signals.values[:, i] for i in range(3))
    beats = processing.xqrs_detect(ecg, fs, verbose=False)

    minutes = beats[1:] / fs / 60
    rate = 60 * fs / np.diff(beats)
    systolic = np.array([abp[a:b].max() for a, b in zip(beats[:-1], beats[1:])])
    diastolic = np.array([abp[a:b].min() for a, b in zip(beats[:-1], beats[1:])])

    # The subject stood up twice, and the ECG electrodes lost contact during
    # the first time
    notes = list(zip(events.sample_indices / fs / 60, events.notes))
    standing = [
        (a, next(b for b, n in notes if b > a and n.startswith("Transition")))
        for a, note in notes
        if note == "Stand up"
    ]
    lost_at = next(a for a, n in notes if n.startswith("Lost ECG"))
    lost = (lost_at, next(b for b, n in notes if b > lost_at and n.startswith("Tr")))

    keep = (rate > 35) & (rate < 150) & (diastolic > 20)
    keep &= (minutes < lost[0]) | (minutes > lost[1])
    trends = [minutes[keep]] + [
        running_median(v[keep]) for v in (rate, systolic, diastolic)
    ]
    # Break the lines where beats are missing
    breaks = np.flatnonzero(np.diff(minutes[keep]) > 5 / 60) + 1
    trends = [np.insert(v.astype(float), breaks, np.nan) for v in trends]
    return {
        "fs": fs,
        "abp": abp,
        "ecg": ecg,
        "angle": angle,
        "beats": beats,
        "beat_minutes": minutes[keep],
        "beat_rate": rate[keep],
        "trends": trends,
        "standing": standing,
        "lost": lost,
    }


def style(ax, colors):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color=colors["grid"], linewidth=0.6)
    ax.set_axisbelow(True)


def draw(data, colors):
    """Draw the figure with the given colors."""
    fs = data["fs"]
    fig = Figure(figsize=(9, 7))
    outer = fig.add_gridspec(
        2, 1, height_ratios=[2.5, 1.5], hspace=0.28, left=0.08, right=0.97,
        top=0.87, bottom=0.07,
    )  # fmt: skip
    trend_grid = outer[0].subgridspec(3, 1, height_ratios=[0.55, 1, 1], hspace=0.25)
    window_grid = outer[1].subgridspec(2, 2, hspace=0.15, wspace=0.08)
    ax_angle = fig.add_subplot(trend_grid[0])
    ax_rate = fig.add_subplot(trend_grid[1], sharex=ax_angle)
    ax_bp = fig.add_subplot(trend_grid[2], sharex=ax_angle)

    # Trends over the whole record
    for ax in (ax_angle, ax_rate, ax_bp):
        style(ax, colors)
        for a, b in data["standing"]:
            ax.axvspan(a, b, color=colors["band"], linewidth=0, zorder=0)
    minutes = np.arange(len(data["angle"]))[::50] / fs / 60
    angle = data["angle"][::50]
    ax_angle.fill_between(minutes, angle, color=colors["muted"], alpha=0.25, lw=0)
    ax_angle.plot(minutes, angle, color=colors["muted"], linewidth=1)
    ax_angle.set(ylim=(-5, 90), yticks=[0, 75], ylabel="Tilt (°)")
    for a, b in data["standing"]:
        ax_angle.text((a + b) / 2, 40, "Standing", ha="center", va="center",
                      color=colors["muted"], fontsize=8)  # fmt: skip

    t, rate, systolic, diastolic = data["trends"]
    ax_rate.plot(data["beat_minutes"], data["beat_rate"], ".", markersize=1.2,
                 color=colors["ecg"], alpha=0.25, markeredgecolor="none")  # fmt: skip
    ax_rate.plot(t, rate, color=colors["ecg"], linewidth=1.6)
    ax_rate.set(ylim=(45, 100), ylabel="Heart rate (bpm)")
    ax_rate.text(sum(data["lost"]) / 2, 50, "ECG lost", ha="center",
                 color=colors["muted"], fontsize=8)  # fmt: skip

    ax_bp.plot(t, systolic, color=colors["systolic"], linewidth=1.6)
    ax_bp.plot(t, diastolic, color=colors["diastolic"], linewidth=1.6)
    ax_bp.text(0.5, 122, "Systolic", color=colors["text"], fontsize=8)
    ax_bp.text(0.5, 60, "Diastolic", color=colors["text"], fontsize=8)
    ax_bp.set(ylim=(40, 135), ylabel="ABP (mmHg)", xlabel="Time (minutes)")
    ax_bp.set_xlim(0, minutes[-1])
    for ax in (ax_angle, ax_rate):
        ax.tick_params(axis="x", length=0, labelbottom=False)

    # A few seconds of the signals, supine and tilted
    beats = data["beats"]
    for column, (key, (label, start)) in enumerate(WINDOWS.items()):
        a, b = int(start * fs), int((start + WINDOW_LENGTH) * fs)
        seconds = np.arange(a, b) / fs - start
        inside = beats[(beats >= a) & (beats < b)]
        ecg, abp = data["ecg"][a:b], data["abp"][a:b]
        ax_ecg = fig.add_subplot(window_grid[0, column])
        ax_abp = fig.add_subplot(window_grid[1, column], sharex=ax_ecg)
        ax_ecg.plot(seconds, ecg, color=colors["ecg"], linewidth=0.9)
        ax_ecg.plot(inside / fs - start, data["ecg"][inside] + 0.08 * np.ptp(ecg),
                    "v", markersize=3.5, color=colors["text"])  # fmt: skip
        ax_abp.plot(seconds, abp, color=colors["systolic"], linewidth=0.9)
        rate = 60 / np.median(np.diff(inside) / fs)
        ax_ecg.set_title(f"{key}   {label}, {rate:.0f} bpm", fontsize=9, loc="left",
                         color=colors["text"])  # fmt: skip
        for ax in (ax_ecg, ax_abp):
            ax.spines[["top", "right"]].set_visible(False)
            ax.set_xlim(0, WINDOW_LENGTH)
        ax_ecg.set_yticks([])
        ax_ecg.tick_params(axis="x", length=0, labelbottom=False)
        ax_abp.set_ylim(40, 130)
        if column == 0:
            ax_ecg.set_ylabel("ECG")
            ax_abp.set(ylabel="ABP (mmHg)", xlabel="Time (seconds)")
        else:
            ax_abp.tick_params(axis="y", labelleft=False)
        for ax in (ax_angle, ax_rate, ax_bp):
            ax.axvline(start / 60, color=colors["text"], linewidth=0.6,
                       linestyle=(0, (2, 2)))  # fmt: skip
        ax_angle.text(start / 60, 90, key, fontsize=8, fontweight="bold",
                      color=colors["text"], ha="center", va="bottom")  # fmt: skip

    fig.suptitle("Heart rate and blood pressure during head-up tilt", x=0.08,
                 ha="left", fontsize=12, fontweight="bold", y=0.97)  # fmt: skip
    fig.text(
        0.08, 0.915,
        "Record 12726, Physiologic Response to Changes in Posture (PhysioNet). "
        "Beats detected with wfdb.processing.xqrs_detect.",
        fontsize=8, color=colors["muted"],
    )  # fmt: skip
    return fig


def main():
    data = load()
    for theme, colors in THEMES.items():
        settings = {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "text.color": colors["text"],
            "axes.labelcolor": colors["muted"],
            "xtick.color": colors["muted"],
            "ytick.color": colors["muted"],
            "axes.edgecolor": colors["grid"],
            "axes.facecolor": colors["surface"],
            "figure.facecolor": colors["surface"],
            "savefig.facecolor": colors["surface"],
        }
        with rc_context(settings):
            fig = draw(data, colors)
            fig.savefig(OUTPUT / f"readme-{theme}.png", dpi=160)


if __name__ == "__main__":
    main()
