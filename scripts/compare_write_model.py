"""Compare the private write model with a released WFDB checkout.

Run from the candidate checkout, for example::

    python scripts/compare_write_model.py /path/to/v5.15.0 /path/to/candidate
    python scripts/compare_write_model.py --masked BASELINE CANDIDATE

The checkouts use the same Python interpreter. Each case runs in a fresh
process and writes into a separate temporary directory. The benchmark repeats
the large no-gap case ten times in each checkout, alternating versions.
The masked mode compares the prototype's digital behavior against a pinned
pre-encoder-refactor commit because 5.15.0 does not support that behavior.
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

EXPECTED_FORMAT_ERRORS = {
    "all-multi-segment-p000878-p000878-2137-10-26-16-57.hea",
    "all-multi-segment-s00001-s00001-2896-10-09-01-56.hea",
    "all-multi-segment-s00001-s00001-2896-10-10-00-31.hea",
    "all-multi-segment-s25047-s25047-2704-05-04-10-44.hea",
    "multi-multi-segment-s00001-s00001-2896-10-09-01-56.hea-digital-expanded",
    "multi-multi-segment-s00001-s00001-2896-10-09-01-56.hea-digital-uniform",
}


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
    variants.extend(
        (
            "multi-"
            + str(path.relative_to("sample-data")).replace("/", "-")
            + f"-{kind}-{layout}",
            str(path.with_suffix("")),
            None,
            None,
            kind,
            layout,
            "record",
            "aligned",
        )
        for path in sorted(Path("sample-data/multi-segment").rglob("*.hea"))
        for kind in ("physical", "digital")
        for layout in ("uniform", "expanded")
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


def _masked_write_cases(destination):
    """Check masked digital writes against a pinned prototype baseline."""
    import numpy as np

    import wfdb

    result = {}

    def files(folder):
        return {
            file.name: hashlib.sha256(file.read_bytes()).hexdigest()
            for file in sorted(folder.iterdir())
        }

    def check_round_trip(expected, path, layout):
        written = wfdb.read_signals(path, kind="digital", layout=layout)
        actual = written.signals.values
        if layout == "uniform":
            expected = [expected[:, channel] for channel in range(expected.shape[1])]
            actual = [actual[:, channel] for channel in range(actual.shape[1])]
        assert len(expected) == len(actual)
        for source, returned in zip(expected, actual):
            source_mask = np.ma.getmaskarray(source)
            np.testing.assert_array_equal(source_mask, np.ma.getmaskarray(returned))
            np.testing.assert_array_equal(
                np.asarray(source)[~source_mask],
                np.asarray(returned)[~source_mask],
            )

    def successful(case, layout, expected, write):
        folder = destination / case
        folder.mkdir()
        path = folder / "copy"
        write(path)
        check_round_trip(expected, path, layout)
        result[case] = {"files": files(folder)}

    for case, path, layout, stop in (
        ("mixed-uniform", "sample-data/mixedsignals", "uniform", None),
        ("mixed-expanded", "sample-data/mixedsignals", "expanded", None),
        ("skew-uniform", "sample-data/100skew", "uniform", None),
        ("skew-expanded", "sample-data/100skew", "expanded", None),
        ("fixed-uniform", "sample-data/multi-segment/041s/041s", "uniform", None),
        ("fixed-expanded", "sample-data/multi-segment/041s/041s", "expanded", None),
        (
            "variable-uniform",
            "sample-data/multi-segment/s00001/s00001-2896-10-10-00-31",
            "uniform",
            10000,
        ),
        (
            "variable-expanded",
            "sample-data/multi-segment/s00001/s00001-2896-10-10-00-31",
            "expanded",
            10000,
        ),
    ):
        read = wfdb.read_signals(path, kind="digital", layout=layout, stop=stop)
        successful(
            case,
            layout,
            read.signals.values,
            lambda output, read=read, case=case: read.write(
                output,
                signal_alignment="aligned",
                formats="80" if case.startswith("variable-") else None,
            ),
        )

    variable = "sample-data/multi-segment/s00001/s00001-2896-10-10-00-31"
    for case, start, stop in (
        ("variable-no-gaps", 4000, 4500),
        ("variable-with-gaps", 0, 4500),
    ):
        read = wfdb.read_signals(
            variable,
            start=start,
            stop=stop,
            channels=[0, 1],
            kind="digital",
            layout="uniform",
        )
        successful(
            case,
            "uniform",
            read.signals.values,
            lambda output, read=read: read.write(output),
        )
        header = wfdb.read_header(destination / case / "copy")
        assert [signal.format for signal in header.signals] == ["80", "80"]

    for case, layout in (
        ("two-formats-uniform", "uniform"),
        ("two-formats-expanded", "expanded"),
    ):
        values = np.ma.array(
            [[1, 2], [3, 4], [5, 6]],
            mask=[[False, False], [False, True], [False, False]],
            dtype="int16",
        )
        expanded = [values[:, 0], values[:, 1]]
        record = wfdb.Record(
            n_sig=2,
            fs=100,
            sig_len=3,
            sig_name=["I", "II"],
            file_name=["one.dat", "two.dat"],
            units=["mV", "mV"],
            fmt=["16", "212"],
            adc_gain=[200.0, 200.0],
            baseline=[0, 0],
            **(
                {"d_signal": values}
                if layout == "uniform"
                else {"e_d_signal": expanded, "samps_per_frame": [1, 1]}
            ),
        )
        successful(
            case,
            layout,
            values if layout == "uniform" else expanded,
            lambda output, record=record, layout=layout: wfdb.write_record(
                output, record, layout=layout
            ),
        )

    segments = []
    for name, fmt, samples in (
        ("segment16", "16", [1, -32768, 3]),
        ("segment212", "212", [4, -2048, 6]),
    ):
        segment = wfdb.Record(
            record_name=name,
            n_sig=1,
            fs=100,
            sig_len=3,
            sig_name=["I"],
            units=["mV"],
            fmt=[fmt],
            adc_gain=[200.0],
            baseline=[0],
            init_value=[samples[0]],
            checksum=[sum(samples)],
            d_signal=np.asarray(samples, dtype="int32").reshape(-1, 1),
        )
        segment.set_defaults()
        segments.append(segment)
    wfdb.MultiRecord(
        record_name="mixed_segments",
        n_sig=1,
        fs=100,
        sig_len=6,
        seg_name=[segment.record_name for segment in segments],
        seg_len=[3, 3],
        segments=segments,
        layout="fixed",
    ).wrsamp(write_dir=str(destination))
    for layout in ("uniform", "expanded"):
        read = wfdb.read_signals(
            destination / "mixed_segments", kind="digital", layout=layout
        )
        successful(
            f"mixed-segments-{layout}",
            layout,
            read.signals.values,
            lambda output, read=read: read.write(output, formats="16"),
        )

    source = destination / "source212"
    wfdb.write_record(
        source,
        wfdb.Record(
            n_sig=1,
            fs=100,
            sig_len=3,
            sig_name=["I"],
            units=["mV"],
            fmt=["212"],
            adc_gain=[200.0],
            baseline=[0],
            d_signal=np.array([[1], [-2048], [3]], dtype="int16"),
        ),
    )
    read212 = wfdb.read_signals(source, kind="digital", layout="uniform")
    recoded = wfdb.Record(
        n_sig=1,
        fs=100,
        sig_len=3,
        sig_name=["I"],
        units=["mV"],
        fmt=["16"],
        adc_gain=[200.0],
        baseline=[0],
        d_signal=read212.signals.values.copy(),
    )
    successful(
        "recode-212-to-16",
        "uniform",
        recoded.d_signal,
        lambda output: wfdb.write_record(output, recoded),
    )
    recoded_file = wfdb.read_record(
        destination / "recode-212-to-16" / "copy",
        kind="digital",
        layout="uniform",
    )
    assert recoded_file.fmt == ["16"]
    assert recoded_file.d_signal[1, 0] == -32768
    read212.signals.values[1, 0] = 7
    successful(
        "filled-gap",
        "uniform",
        read212.signals.values,
        lambda output: read212.write(output),
    )

    for case, value, message in (
        ("marker-collision", -2048, "collides with format 212"),
        ("out-of-range", 2048, "exceed format 212"),
    ):
        folder = destination / case
        folder.mkdir()
        record = wfdb.Record(
            n_sig=1,
            fs=100,
            sig_len=1,
            sig_name=["I"],
            units=["mV"],
            fmt=["212"],
            adc_gain=[200.0],
            baseline=[0],
            d_signal=np.ma.array([[value]], mask=np.ma.nomask, dtype="int16"),
        )
        try:
            wfdb.write_record(folder / "copy", record)
        except ValueError as error:
            assert message in str(error)
            assert not list(folder.iterdir()), "Validation created an output file"
            result[case] = {"error": str(error), "folder_empty": True}
        else:
            raise AssertionError(f"{case} unexpectedly wrote a file")

    for path in sorted(Path("sample-data/multi-segment").rglob("*.hea")):
        for kind in ("physical", "digital"):
            for layout in ("uniform", "expanded"):
                case = (
                    "multi-signals-"
                    + str(path.relative_to("sample-data")).replace("/", "-")
                    + f"-{kind}-{layout}"
                )
                folder = destination / case
                folder.mkdir()
                try:
                    read = wfdb.read_signals(
                        path.with_suffix(""),
                        kind=kind,
                        layout=layout,
                        stop=20,
                    )
                    read.write(folder / "copy", signal_alignment="aligned")
                except Exception as error:
                    message = str(error).replace(str(Path.cwd()), "<checkout>")
                    result[case] = {"error": f"{type(error).__name__}: {message}"}
                else:
                    result[case] = {"files": files(folder)}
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
        elif sys.argv[2] == "masked":
            result = _masked_write_cases(Path(sys.argv[3]))
        else:
            result = _benchmark(sys.argv[2].removeprefix("benchmark-"))
        print(json.dumps(result, sort_keys=True))
        return

    if len(sys.argv) == 4 and sys.argv[1] == "--masked":
        baseline, candidate = (Path(value).resolve() for value in sys.argv[2:])
        old = _run_worker(baseline, "masked")
        new = _run_worker(candidate, "masked")
        mismatches = {
            case: {"baseline": old.get(case), "candidate": new.get(case)}
            for case in old.keys() | new.keys()
            if old.get(case) != new.get(case)
        }
        print(
            json.dumps(
                {
                    "cases": len(old),
                    "byte_mismatches": mismatches,
                    "unsupported_cases": {
                        case: value["error"]
                        for case, value in old.items()
                        if "error" in value
                    },
                },
                indent=2,
                sort_keys=True,
            )
        )
        if mismatches:
            raise SystemExit(1)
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
    expected_error_changes = {
        case: difference
        for case, difference in mismatches.items()
        if (
            case in EXPECTED_FORMAT_ERRORS
            and difference["baseline"] == {"error": "KeyError: None"}
            and (difference["candidate"] or {})
            .get("error", "")
            .startswith("ValueError: Digital values need a target fmt for channel(s) ")
        )
        or (
            case == "all-n8_evoked_raw_95_F1_R9.hea"
            and (difference["baseline"] or {})
            .get("error", "")
            .startswith("TypeError: ('Channel 0 of field `adc_res` must be")
            and (difference["candidate"] or {})
            .get("error", "")
            .startswith("TypeError: ('Channel 0 of field `adc_res` must be")
        )
    }
    mismatches = {
        case: difference
        for case, difference in mismatches.items()
        if case not in expected_error_changes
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
                "expected_error_changes": expected_error_changes,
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
