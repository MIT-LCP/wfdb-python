"""Regenerate segmented-read pickle fixtures with the v6.0.0 source tree."""

import pickle
from pathlib import Path

import wfdb


HERE = Path(__file__).parent

cases = {
    "fixed_uniform.pkl": (
        "sample-data/multi-segment/fixed1/v102s",
        dict(layout="uniform", start=74996, stop=75004, channels=[3, 0]),
    ),
    "variable_expanded.pkl": (
        "sample-data/multi-segment/s25047/s25047-2704-05-04-10-44",
        dict(
            layout="expanded",
            start=25735,
            stop=25750,
            channel_names=["ABP", "II"],
        ),
    ),
}

for filename, (path, options) in cases.items():
    data = wfdb.read_segments(path, **options)
    (HERE / filename).write_bytes(pickle.dumps(data, protocol=4))
