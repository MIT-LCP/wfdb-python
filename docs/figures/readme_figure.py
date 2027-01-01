"""Draw the README figure, in light and dark versions.

The figure shows the heart rate of a volunteer through a series of head-up
tilts and stand-ups, from record 12726 of the Physiologic Response to Changes
in Posture database on PhysioNet (https://physionet.org/content/prcp/), which
is in ``sample-data``. Run it from the root of the repository, with the
``plot`` extra installed:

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
        "band": "#ececec",
        "line": "#257de0",
    },
    "dark": {
        "surface": "#0d1117",
        "text": "#efefef",
        "muted": "#9c9c9c",
        "grid": "#2a2f36",
        "band": "#222a33",
        "line": "#338ced",
    },
}
# Seconds of ECG to show in full, from the start of the record
STRIPS = {"Lying flat": 120.0, "Tilted upright": 480.0}
STRIP_LENGTH = 5.0
# Event notes that start and end each change in posture
POSTURES = {
    "Initiate slow tilt up": ("Slow tilt", "Conclude slow tilt down"),
    "Initiate rapid tilt up": ("Rapid tilt", "Conclude rapid tilt down"),
    "Stand up": ("Standing", "Transition back to supine"),
}


def running_median(values, width=15):
    """Smooth beat-to-beat values with a running median."""
    padded = np.pad(values, width // 2, mode="edge")
    windows = np.lib.stride_tricks.sliding_window_view(padded, width)
    return np.median(windows, axis=1)


def load():
    """Read the ECG and events, and detect the heartbeats."""
    record = wfdb.read_record("sample-data/12726", layout="uniform", channels=[1])
    events = wfdb.read_annotations("sample-data/12726.anI")
    fs = record.metadata.fs
    ecg = record.signals.values[:, 0]
    beats = processing.xqrs_detect(ecg, fs, verbose=False)

    notes = list(zip(events.sample_indices / fs / 60, events.notes))
    postures = [
        (label, start, next(t for t, n in notes if t > start and n == end))
        for start, note in notes
        if note in POSTURES
        for label, end in [POSTURES[note]]
    ]
    # The ECG electrodes lost contact during the first stand-up
    lost_at = next(t for t, n in notes if n.startswith("Lost ECG"))
    lost = (lost_at, next(t for t, n in notes if t > lost_at and "supine" in n))

    # The recording ends with an artifact, followed by a flat line
    ends = np.flatnonzero(np.abs(np.diff(ecg)) > 0.01)[-1] - 10 * fs

    minutes = beats[1:] / fs / 60
    rate = 60 * fs / np.diff(beats)
    keep = (rate > 35) & (rate < 150) & (beats[1:] < ends)
    keep &= (minutes < lost[0]) | (minutes > lost[1])
    minutes, rate = minutes[keep], rate[keep]
    trend = running_median(rate)
    # Break the line where beats are missing
    gaps = np.flatnonzero(np.diff(minutes) > 5 / 60) + 1
    return {
        "fs": fs,
        "ecg": ecg,
        "beats": beats,
        "minutes": minutes,
        "rate": rate,
        "trend_minutes": np.insert(minutes, gaps, np.nan),
        "trend": np.insert(trend, gaps, np.nan),
        "postures": postures,
        "lost": lost,
        "length": len(ecg) / fs / 60,
    }


def draw(data, colors):
    """Draw the figure with the given colors."""
    fs = data["fs"]
    fig = Figure(figsize=(9, 5.2))
    grid = fig.add_gridspec(
        2, 2, height_ratios=[1.5, 1], hspace=0.55, wspace=0.08, left=0.08,
        right=0.98, top=0.83, bottom=0.1,
    )  # fmt: skip

    # Heart rate over the whole record, with each change in posture shaded
    ax = fig.add_subplot(grid[0, :])
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color=colors["grid"], linewidth=0.6)
    ax.set_axisbelow(True)
    for label, start, end in data["postures"]:
        ax.axvspan(start, end, color=colors["band"], linewidth=0, zorder=0)
        ax.text((start + end) / 2, 101, label, ha="center", va="bottom",
                fontsize=8, color=colors["muted"])  # fmt: skip
    ax.plot(data["minutes"], data["rate"], ".", markersize=1.2, alpha=0.25,
            color=colors["line"], markeredgecolor="none")  # fmt: skip
    ax.plot(data["trend_minutes"], data["trend"], color=colors["line"], lw=1.6)
    ax.text(sum(data["lost"]) / 2, 52, "ECG lost", ha="center", fontsize=8,
            color=colors["muted"])  # fmt: skip
    ax.set(ylim=(48, 100), xlim=(0, data["length"]))
    ax.set(ylabel="Heart rate (beats/min)", xlabel="Time (minutes)")
    for label, start in STRIPS.items():
        ax.axvline(start / 60, color=colors["text"], linewidth=0.7,
                   linestyle=(0, (2, 2)))  # fmt: skip
        ax.annotate(label, (start / 60, 50), xytext=(4, 0),
                    textcoords="offset points", fontsize=8, va="bottom",
                    color=colors["text"])  # fmt: skip

    # A few seconds of ECG lying flat and tilted, with the detected beats
    beats = data["beats"]
    for column, (label, start) in enumerate(STRIPS.items()):
        a, b = int(start * fs), int((start + STRIP_LENGTH) * fs)
        ecg = data["ecg"][a:b]
        inside = beats[(beats >= a) & (beats < b)]
        strip = fig.add_subplot(grid[1, column])
        strip.plot(np.arange(a, b) / fs - start, ecg, color=colors["line"], lw=0.9)
        strip.plot(inside / fs - start, data["ecg"][inside] + 0.1 * np.ptp(ecg),
                   "v", markersize=3.5, color=colors["text"])  # fmt: skip
        rate = 60 / np.median(np.diff(inside) / fs)
        strip.set_title(f"{label} ({start / 60:.0f} min): {rate:.0f} beats/min",
                        fontsize=9, loc="left", color=colors["text"])  # fmt: skip
        strip.spines[["top", "right", "left"]].set_visible(False)
        strip.set(xlim=(0, STRIP_LENGTH), yticks=[], xlabel="Time (seconds)")
        if column == 0:
            strip.set_ylabel("ECG")

    fig.suptitle("Heart rate through changes in posture", x=0.08, ha="left",
                 fontsize=12, fontweight="bold", y=0.96)  # fmt: skip
    fig.text(
        0.08, 0.895,
        "Record 12726 of the Physiologic Response to Changes in Posture "
        "database, with beats detected by wfdb.processing.xqrs_detect",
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
            draw(data, colors).savefig(OUTPUT / f"readme-{theme}.png", dpi=160)


if __name__ == "__main__":
    main()
