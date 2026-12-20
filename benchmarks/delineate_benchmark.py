"""Compare processing.delineate with manual annotations on QTDB and LUDB.

The QT Database (QTDB) and the Lobachevsky University Electrocardiography
Database (LUDB) are open-access PhysioNet databases. Download and unpack them
first, for example:

    wget -r -N -c -np https://physionet.org/files/qtdb/1.0.0/
    wget -r -N -c -np https://physionet.org/files/ludb/1.0.1/

Then run, from the root of the repository:

    uv run python benchmarks/delineate_benchmark.py QTDB_DIR LUDB_DIR

Options:

    --quick      use every sixth QTDB record and every fifth LUDB record
    --neurokit   add a column for NeuroKit2's ecg_delineate (method "dwt"),
                 given the same QRS locations; needs the neurokit2 package,
                 for example with ``uv run --with neurokit2 python ...``
    --json FILE  also write the results to FILE

For each reference onset, peak or end, a detection within 150 ms is a match,
and its error is the detection minus the reference, in ms. On the QTDB, the
QRS locations come from xqrs_detect on the first lead, and the "best" rows
use the better of the two leads for each annotation, as in Martinez et al.
(2004). The ecgpuwave rows use the pu0 and pu1 annotations that come with the
QTDB. On the LUDB, the QRS locations come from the reference annotations, and
each of the 12 leads is scored on its own against its own annotations. LUDB
was not used to choose any parameters of the method.
"""

import argparse
import json
import warnings
from collections import defaultdict
from pathlib import Path

import numpy as np

import wfdb
from wfdb.processing import delineate, xqrs_detect

KINDS = ["Pon", "P", "Poff", "QRSon", "QRS", "QRSoff", "T", "Toff"]
PEAKS = {"p": "P", "N": "QRS", "t": "T"}
TOLERANCE_MS = 150
LUDB_LEADS = ["i", "ii", "iii", "avr", "avl", "avf"]
LUDB_LEADS += ["v1", "v2", "v3", "v4", "v5", "v6"]

# NeuroKit2 output columns for each kind of fiducial point
NEUROKIT_KEYS = {
    "Pon": "ECG_P_Onsets",
    "P": "ECG_P_Peaks",
    "Poff": "ECG_P_Offsets",
    "QRSon": "ECG_R_Onsets",
    "QRSoff": "ECG_R_Offsets",
    "T": "ECG_T_Peaks",
    "Toff": "ECG_T_Offsets",
}


def fiducials(ann):
    """Map an annotation in ecgpuwave conventions to {kind: sorted samples}."""
    out = defaultdict(list)
    symbols, samples = ann.symbol, ann.sample
    n = len(symbols)
    for i, (sym, x) in enumerate(zip(symbols, samples)):
        if sym in PEAKS:
            out[PEAKS[sym]].append(x)
        elif sym == "(":
            j = i + 1
            while j < n and symbols[j] in "()":
                j += 1
            if j < n and symbols[j] in PEAKS:
                out[PEAKS[symbols[j]] + "on"].append(x)
        elif sym == ")":
            j = i - 1
            while j >= 0 and symbols[j] in "()":
                j -= 1
            if j >= 0 and symbols[j] in PEAKS:
                out[PEAKS[symbols[j]] + "off"].append(x)
    return {k: np.array(sorted(v)) for k, v in out.items()}


def ours(sig, fs, qrs_inds):
    return fiducials(delineate(sig, fs, qrs_inds))


def neurokit(sig, fs, qrs_inds):
    """Delineate with NeuroKit2, given the same QRS locations."""
    import neurokit2 as nk

    # The QRS peaks are the given QRS locations, so they are not scored
    qrs_inds = np.asarray(qrs_inds, dtype=int)
    out = {}
    if len(qrs_inds) < 3:
        return out
    clean = nk.ecg_clean(sig, sampling_rate=fs)
    try:
        _, waves = nk.ecg_delineate(
            clean, qrs_inds, sampling_rate=fs, method="dwt", show=False
        )
    except Exception:
        return out
    for kind, key in NEUROKIT_KEYS.items():
        values = np.asarray(waves.get(key, []), dtype=float)
        out[kind] = np.sort(values[np.isfinite(values)].astype(int))
    return out


def nearest(arr, x, tol):
    if arr is None or len(arr) == 0:
        return None
    i = np.searchsorted(arr, x)
    best = None
    for j in (i - 1, i):
        if 0 <= j < len(arr) and (best is None or abs(arr[j] - x) < abs(best - x)):
            best = arr[j]
    return best if best is not None and abs(best - x) <= tol else None


class Score:
    """Errors and counts for one method, over many records."""

    def __init__(self):
        self.errors = defaultdict(list)
        self.found = defaultdict(int)
        self.total = defaultdict(int)
        self.reported = set()
        self.no_p_beats = 0
        self.false_p = 0

    def add(self, ref, dets, fs, beats=None):
        """Score detections (one dict per lead) against reference points.

        For each reference point, the lead with the smallest error is used.
        """
        tol = TOLERANCE_MS * fs / 1000
        self.reported.update(k for d in dets for k in d)
        for kind in KINDS:
            for x in ref.get(kind, []):
                self.total[kind] += 1
                matches = [nearest(d.get(kind), x, tol) for d in dets]
                matches = [m for m in matches if m is not None]
                if matches:
                    error = min((m - x for m in matches), key=abs)
                    self.errors[kind].append(error * 1000 / fs)
                    self.found[kind] += 1
        # Reference beats without a P wave, and how many got one anyway
        for b in [] if beats is None else beats:
            lo, hi = b - 0.3 * fs, b - 0.04 * fs
            if any(lo <= x <= hi for x in ref.get("P", [])):
                continue
            self.no_p_beats += 1
            if any(any(lo <= x <= hi for x in d.get("P", [])) for d in dets):
                self.false_p += 1

    def rows(self):
        out = {}
        for kind in KINDS:
            e = np.array(self.errors[kind])
            total = self.total[kind]
            reported = total and kind in self.reported
            out[kind] = {
                "n": total,
                "found": 100 * self.found[kind] / total if reported else None,
                "mean": float(np.mean(e)) if len(e) else None,
                "sd": float(np.std(e)) if len(e) else None,
                "median": float(np.median(e)) if len(e) else None,
            }
        out["P"]["false_p"] = [self.false_p, self.no_p_beats]
        return out


def show(title, rows):
    print(f"\n{title}")
    print(f"{'':8}{'n':>6}{'found %':>9}{'mean ms':>9}{'sd ms':>7}{'median':>8}")
    for kind in KINDS:
        r = rows[kind]
        if r["found"] is None:
            continue
        line = f"{kind:8}{r['n']:6d}{r['found']:9.1f}"
        if r["mean"] is not None:
            line += f"{r['mean']:9.1f}{r['sd']:7.1f}{r['median']:8.1f}"
        print(line)
    fp, no_p = rows["P"]["false_p"]
    if no_p:
        print(f"P wave found in {fp} of {no_p} beats without one")


def read_signals(path):
    """Return the physical signals of a record and its sampling frequency."""
    record = wfdb.read_record(path, kind="physical", layout="uniform")
    return record.signals.values, record.metadata.fs


def qtdb(path, quick, methods):
    path = Path(path)
    records = (path / "RECORDS").read_text().split()
    if quick:
        records = records[::6]
    names = [f"{m}_{v}" for m in methods for v in ("lead0", "best")]
    names += ["ecgpuwave_lead0", "ecgpuwave_best"]
    scores = {name: Score() for name in names}
    for rec in records:
        sig, fs = read_signals(path / rec)
        ref = fiducials(wfdb.read_annotations(path / rec, annotator="q1c"))
        beats = ref.get("QRS", [])
        qrs_inds = xqrs_detect(sig[:, 0], fs, verbose=False)
        for method, func in methods.items():
            dets = [func(sig[:, ch], fs, qrs_inds) for ch in range(sig.shape[1])]
            scores[f"{method}_lead0"].add(ref, dets[:1], fs, beats)
            scores[f"{method}_best"].add(ref, dets, fs, beats)
        pu = [
            fiducials(wfdb.read_annotations(path / rec, annotator=e))
            for e in ("pu0", "pu1")
        ]
        scores["ecgpuwave_lead0"].add(ref, pu[:1], fs, beats)
        scores["ecgpuwave_best"].add(ref, pu, fs, beats)
    out = {name: score.rows() for name, score in scores.items()}
    for name, rows in out.items():
        show(f"QTDB, {name} ({len(records)} records)", rows)
    return out


def ludb(path, quick, methods):
    path = Path(path)
    records = [r.split("/")[-1] for r in (path / "RECORDS").read_text().split()]
    if quick:
        records = records[::5]
    scores = {f"{m}_{v}": Score() for m in methods for v in ("lead_ii", "all")}
    for rec in records:
        sig, fs = read_signals(path / "data" / rec)
        for i, lead in enumerate(LUDB_LEADS):
            ref = fiducials(wfdb.read_annotations(path / "data" / rec, annotator=lead))
            beats = ref.get("QRS", [])
            if len(beats) == 0:
                continue
            # Only score the annotated stretch of each lead
            lo = min(v.min() for v in ref.values() if len(v))
            hi = max(v.max() for v in ref.values() if len(v))
            ref = {k: v[(v >= lo) & (v <= hi)] for k, v in ref.items()}
            for method, func in methods.items():
                det = func(sig[:, i], fs, beats)
                scores[f"{method}_all"].add(ref, [det], fs, beats)
                if lead == "ii":
                    scores[f"{method}_lead_ii"].add(ref, [det], fs, beats)
    out = {name: score.rows() for name, score in scores.items()}
    for name, rows in out.items():
        show(f"LUDB, {name} ({len(records)} records)", rows)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("qtdb", help="directory of the unpacked QTDB")
    parser.add_argument("ludb", help="directory of the unpacked LUDB")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--neurokit", action="store_true")
    parser.add_argument("--json")
    args = parser.parse_args()

    warnings.simplefilter("ignore")
    methods = {"delineate": ours}
    if args.neurokit:
        methods["neurokit2"] = neurokit
    result = {
        "qtdb": qtdb(args.qtdb, args.quick, methods),
        "ludb": ludb(args.ludb, args.quick, methods),
    }
    if args.json:
        Path(args.json).write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
