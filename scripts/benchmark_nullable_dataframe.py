"""Measure the cost of nullable digital DataFrame chunks.

Run from the repository root with the prototype on PYTHONPATH::

    PYTHONPATH=src python scripts/benchmark_nullable_dataframe.py
"""

import json
import platform
import statistics
import time
import tracemalloc

import numpy as np
import pandas as pd

import wfdb


def measure(build, repetitions=20):
    """Measure repeated conversion of one already loaded 50,000-frame chunk."""
    timings = []
    peaks = []
    for _ in range(repetitions):
        tracemalloc.start()
        start = time.perf_counter()
        frame = build()
        timings.append((time.perf_counter() - start) * 1000)
        peaks.append(tracemalloc.get_traced_memory()[1] / 1048576)
        tracemalloc.stop()
        assert len(frame) == 50000
    return {
        "runs": repetitions,
        "median_ms": statistics.median(timings),
        "median_peak_python_mib": statistics.median(peaks),
        "min_ms": min(timings),
        "max_ms": max(timings),
    }


def main():
    """Compare plain integers and pandas nullable integers on the same data."""
    read = wfdb.read_signals(
        "sample-data/100skew",
        stop=50000,
        kind="digital",
        layout="uniform",
    )
    values = read.signals.values
    names = [channel.name for channel in read.metadata.signals]
    plain = measure(lambda: pd.DataFrame(np.asarray(values), columns=names))
    nullable = measure(
        lambda: pd.DataFrame(
            {
                name: pd.Series(values[:, index], dtype="Int64")
                for index, name in enumerate(names)
            }
        )
    )
    print(
        json.dumps(
            {
                "record": "sample-data/100skew",
                "frames": len(values),
                "kind": "digital",
                "layout": "uniform",
                "missing": bool(np.any(np.ma.getmaskarray(values))),
                "machine": platform.platform(),
                "python": platform.python_version(),
                "numpy": np.__version__,
                "pandas": pd.__version__,
                "plain": plain,
                "nullable": nullable,
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
