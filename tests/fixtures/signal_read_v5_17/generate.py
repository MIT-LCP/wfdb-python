"""Regenerate these fixtures while running the wfdb v5.17.0 source tree."""

import pickle
from pathlib import Path

import wfdb

CASES = {
    "physical_uniform": (
        "sample-data/100",
        {"kind": "physical", "layout": "uniform", "stop": 5},
    ),
    "physical_expanded": (
        "sample-data/test01_00s_frame",
        {"kind": "physical", "layout": "expanded", "stop": 3},
    ),
    "digital_uniform": (
        "sample-data/100",
        {"kind": "digital", "layout": "uniform", "stop": 5},
    ),
    "digital_expanded": (
        "sample-data/test01_00s_frame",
        {"kind": "digital", "layout": "expanded", "stop": 3},
    ),
    "digital_multi_segment": (
        "sample-data/multi-segment/fixed1/v102s",
        {
            "kind": "digital",
            "layout": "uniform",
            "start": 74996,
            "stop": 75004,
            "channels": [3, 0],
        },
    ),
}


if __name__ == "__main__":
    destination = Path(__file__).parent
    for name, (path, options) in CASES.items():
        read = wfdb.read_signals(path, **options)
        assert "_record" in vars(read) and "_model" not in vars(read)
        (destination / f"{name}.pkl").write_bytes(pickle.dumps(read, protocol=4))
