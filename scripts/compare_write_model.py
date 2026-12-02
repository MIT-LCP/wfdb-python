"""Compare the private write model with a released WFDB checkout.

Run from the candidate checkout, for example::

    python scripts/compare_write_model.py /path/to/v5.15.0 /path/to/candidate

The checkouts use the same Python interpreter. Each case runs in a fresh
process and writes into a separate temporary directory. The benchmark repeats
the large no-gap case ten times in each checkout, alternating versions.
"""

import hashlib
import json
import os
import platform
import resource
import subprocess
import sys
import tempfile
import time
import tracemalloc
from contextlib import redirect_stdout
from pathlib import Path

CASES = (
    ("100", "sample-data/100", 30, None, "aligned"),
    ("100-one-channel", "sample-data/100", 30, [1], "aligned"),
    ("mixed", "sample-data/mixedsignals", 20, [0, 3], "aligned"),
    ("skew", "sample-data/100skew", 30, None, "aligned"),
    ("skew-raw-full", "sample-data/100skew", None, None, "raw"),
    ("multiframe", "sample-data/test01_00s", 20, None, "aligned"),
    (
        "fixed-segments",
        "sample-data/multi-segment/041s/041s",
        20,
        None,
        "aligned",
    ),
)


def _rss_bytes():
    """Return the current process's peak resident memory in bytes."""
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak if sys.platform == "darwin" else peak * 1024


def _write_cases(destination):
    """Write representative records and return their file hashes."""
    import wfdb

    result = {}
    variants = [
        (
            f"{name}-{kind}-{layout}-{writer}",
            path,
            stop,
            channels,
            kind,
            layout,
            writer,
            alignment,
        )
        for name, path, stop, channels, alignment in CASES
        for kind in ("physical", "digital")
        for layout in ("uniform", "expanded")
        for writer in ("record", "signals")
    ]
    variants.extend(
        (
            "all-" + str(path.relative_to("sample-data")).replace("/", "-"),
            str(path.with_suffix("")),
            20,
            None,
            "digital",
            "uniform",
            "record",
            "aligned",
        )
        for path in sorted(Path("sample-data").rglob("*.hea"))
    )
    for case, path, stop, channels, kind, layout, writer, alignment in variants:
        folder = destination / case
        folder.mkdir()
        try:
            with redirect_stdout(sys.stderr):
                reader = wfdb.read_record if writer == "record" else wfdb.read_signals
                record = reader(
                    path,
                    stop=stop,
                    channels=channels,
                    kind=kind,
                    layout=layout,
                    signal_alignment=alignment,
                )
                if writer == "record":
                    wfdb.write_record(
                        folder / "copy", record, signal_alignment=alignment
                    )
                else:
                    record.write(folder / "copy", signal_alignment=alignment)
        except Exception as error:
            message = str(error).replace(str(Path.cwd()), "<checkout>")
            result[case] = {"error": f"{type(error).__name__}: {message}"}
        else:
            result[case] = {
                "files": {
                    file.name: hashlib.sha256(file.read_bytes()).hexdigest()
                    for file in sorted(folder.iterdir())
                }
            }
    return result


def _benchmark(writer):
    """Measure one full large read and write in a fresh process."""
    import numpy as np

    import wfdb

    with tempfile.TemporaryDirectory() as directory:
        tracemalloc.start()
        start = time.perf_counter()
        if writer == "record":
            record = wfdb.read_record(
                "sample-data/100skew", kind="digital", layout="uniform"
            )
            after_read = time.perf_counter()
            wfdb.write_record(
                Path(directory) / "copy", record, signal_alignment="aligned"
            )
            n_frames = record.sig_len
        else:
            read = wfdb.read_signals(
                "sample-data/100skew", kind="digital", layout="uniform"
            )
            after_read = time.perf_counter()
            read.write(Path(directory) / "copy", signal_alignment="aligned")
            n_frames = read.metadata.n_frames
        elapsed = time.perf_counter() - start
        _, peak_python = tracemalloc.get_traced_memory()
        tracemalloc.stop()
    return {
        "seconds": elapsed,
        "read_seconds": after_read - start,
        "write_seconds": elapsed - (after_read - start),
        "peak_python_bytes": peak_python,
        "peak_rss_bytes": _rss_bytes(),
        "n_frames": n_frames,
        "numpy": np.__version__,
        "python": platform.python_version(),
        "machine": platform.platform(),
    }


def _run_worker(source, mode):
    """Run a worker with one checkout on the Python import path."""
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(source / "src")
    with tempfile.TemporaryDirectory() as directory:
        process = subprocess.run(
            [
                sys.executable,
                str(Path(__file__).resolve()),
                "--worker",
                mode,
                directory,
            ],
            cwd=source,
            env=environment,
            capture_output=True,
            text=True,
            check=True,
        )
    return json.loads(process.stdout)


def main():
    """Compare bytes, then report repeated no-gap read/write measurements."""
    if len(sys.argv) > 1 and sys.argv[1] == "--worker":
        if sys.argv[2] == "compare":
            result = _write_cases(Path(sys.argv[3]))
        else:
            result = _benchmark(sys.argv[2].removeprefix("benchmark-"))
        print(json.dumps(result, sort_keys=True))
        return

    if len(sys.argv) != 3:
        raise SystemExit("usage: compare_write_model.py BASELINE CANDIDATE")
    baseline, candidate = (Path(value).resolve() for value in sys.argv[1:])
    old = _run_worker(baseline, "compare")
    new = _run_worker(candidate, "compare")
    mismatches = {
        case: {"baseline": old.get(case), "candidate": new.get(case)}
        for case in old.keys() | new.keys()
        if old.get(case) != new.get(case)
    }
    benchmark = {
        writer: {"baseline": [], "candidate": []} for writer in ("record", "signals")
    }
    for writer in benchmark:
        for _ in range(10):
            benchmark[writer]["baseline"].append(
                _run_worker(baseline, f"benchmark-{writer}")
            )
            benchmark[writer]["candidate"].append(
                _run_worker(candidate, f"benchmark-{writer}")
            )
    print(
        json.dumps(
            {
                "cases": len(old),
                "written_cases": sum("files" in value for value in old.values()),
                "unsupported_cases": {
                    key: value["error"]
                    for key, value in old.items()
                    if "error" in value
                },
                "byte_mismatches": mismatches,
                "benchmark": benchmark,
            },
            indent=2,
            sort_keys=True,
        )
    )
    if mismatches:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
