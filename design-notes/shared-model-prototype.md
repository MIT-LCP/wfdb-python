# Private read/write model prototype

This is an experiment for #852, #857, #744, and #749. It makes no public
result-type change. The current modern writers convert the current mutable
`Record` fields into `_WriteModel` immediately before writing. The model holds
one per-channel field snapshot and references the selected sample array. It
resolves skew at conversion. Neither modern writer constructs a temporary
`Record`; a regression test pins down that narrow claim. `_WriteModel` still
inherits `BaseRecord`, `HeaderMixin`, and `SignalMixin` and copies channel
fields into Record-style lists. It therefore exercises the old encoder through
a Record-like object rather than proving an independent model boundary.
`SignalRead.write` takes this path without deep-copying its sample arrays.

## Results so far

- The existing alignment and write tests pass unchanged. The complete offline
  suite passes with the compatible PhysioNet test dependency.
- `scripts/compare_write_model.py` compared v5.15.0 with this branch, file by
  file. It exercised both writers, both value kinds and layouts, selected
  channels, aligned and raw skew, multi-frequency data, fixed-layout segments,
  and every sample-data header in digital uniform mode. It now also covers all
  54 headers under `sample-data/multi-segment` in both kinds and layouts at full
  length: 216 extra cases, of which 188 write files. Across all 360 cases,
  306 write files and every one is byte-identical. Of the remaining 54,
  six now give an explicit missing-format error where 5.15.0 raised
  `KeyError: None`; all six are named in the script. The others fail for the
  same stated reason in both versions (for example, unsupported format 310
  or a layout header with no samples). The script lists each case and reason.
- A model converted after edits sees current channel names and values. Its
  arrays share storage with the source, so conversion makes no full value
  copy. The existing tests cover in-place edits, replacement, channel removal,
  changed skew, short raw reads, copy, deepcopy, and pickle.
- A masked digital array with no gaps uses `np.ma.nomask` and shares its data
  with the encoder. A masked gap is recoded to the *target* format's marker;
  filling it first writes the filled value. A valid value colliding with the
  marker, or outside the target range, fails before a file is made.
  The script's `--masked` mode now checks masked writes from single and
  multi-segment reads, including absent channels, mixed formats, skew in
  both layouts, recoding to a new target format, a filled gap, and errors
  that must leave the destination empty. The targeted successful cases are
  read back and checked for the same mask and unmasked values. It also
  exercises all 54
  multi-segment headers through `SignalRead.write` in both kinds and layouts,
  using a short selection to keep the comparison bounded. That makes 234
  masked-mode cases, including 216 from the multi-segment header set. This
  mode should use the prototype head immediately before the direct encoder
  change as its baseline. The released 5.15.0 writer does not support these
  masks.
- `read_signals(kind="digital")` now builds a mask from each loaded segment
  before flattening. Fixed and variable layouts, absent channels, expanded
  values, uniform partial frames, and digital-to-physical-to-digital
  conversion preserve the tested gaps. A mixed-format conversion that failed
  in 5.15.0 passes in the prototype. Single-segment and fixed-layout reads
  match channels by position, since names can repeat or be blank; variable
  layouts retain name matching. Regression tests cover both duplicate and
  blank names across formats 16 and 212.
  A variable-layout digital read may have gaps in channels whose flattened
  format is unknown. The writer uses a channel's format when its loaded
  segments agree. Channels absent from every loaded segment, or present in
  segments with different formats, need an explicit target via
  `SignalRead.write(formats=...)`. Masked `Record` values with no format also
  require one, whether or not a gap is present. The target format determines
  the missing marker; the source values are widened first if necessary.
  Two selected channels from the variable-layout sample write as format 80
  in both a gap-free and a gapped window. Two other channels have no samples
  in those windows, so they cannot inherit that choice without an explicit
  `formats=` value.
- `np.asarray`, `.data`, and SciPy `filtfilt` drop a digital mask. Pandas
  nullable integers preserve it, including across chunk boundaries. NumPy
  masked reductions respect it, but a reduction after `np.asarray` does not.
  Bare arrays therefore need an explicit missing policy in `write_signals`.
  The masked-array prototype changes the type of every digital read, even
  when no values are missing. Comparisons with a format's marker do not
  identify masked gaps; use `np.ma.getmaskarray(values)` instead.
- The mixed-format case explains why this is necessary. The flattened digital
  `Record` reports format 16, but the second segment's missing marker remains
  `-2048`. The prototype's `SignalRead` mask captures it before flattening,
  allowing `to_physical()` to produce NaN. The legacy `Record.dac()` path still
  lacks that mask and needs a separate transition decision.

## Repeatable benchmark

Run from this checkout with the same Python environment in both worktrees:

```sh
WFDB_BENCHMARK_RUNS=30 python scripts/compare_write_model.py /path/to/v5.15.0 /path/to/prototype
python scripts/compare_write_model.py --masked /path/to/pre-encoder /path/to/prototype
```

The benchmark reads all 650,000 frames of `sample-data/100skew` as digital,
uniform, aligned values, then writes them with
`signal_alignment="aligned"`. Thirty runs per version alternate checkouts, each
in a fresh process and destination directory. Measurements below were taken on
macOS 15.7.3, Apple Silicon, Python 3.11.13, and NumPy 2.4.6. Baseline is
tag `v5.15.0` (`eb38177`); the candidate is this branch. Times cover read
and write. `tracemalloc` starts immediately before reading. Peak RSS includes
interpreter and import memory, so it is noisier than the Python allocation
measurement. Memory columns show medians of each run's peak.
"Record" means `read_record`/`write_record`; "Signals" means
`read_signals`/`SignalRead.write`.

| Path | Version | Median ms (IQR; full range) | Python MiB | RSS MiB |
| --- | --- | ---: | ---: | ---: |
| Record | 5.15.0 | 22.08 (21.79–22.56; 21.41–24.11) | 31.775 | 123.63 |
| Record | Prototype | 21.83 (21.47–22.10; 21.29–25.40) | 31.773 | 124.13 |
| Signals | 5.15.0 | 17.99 (17.76–18.16; 17.40–24.67) | 41.685 | 132.33 |
| Signals | Prototype | 19.48 (19.31–19.66; 18.68–20.52) | 42.923 | 137.54 |

The median time and memory differences are within 10%. The `SignalRead` path is
8.3% slower and uses 3.0% more peak Python allocation than 5.15.0. This
checks the no-gap path; it does not predict the cost when gaps exist. The
comparison covers 360 cases. All 306 successful write cases have byte-identical
files. Six missing-format cases now raise a specific `ValueError` instead of
`KeyError: None`. The 234-case masked comparison
against the pinned pre-encoder prototype has no byte or outcome differences.

For nullable DataFrames, run `scripts/benchmark_nullable_dataframe.py` with
`PYTHONPATH=src`. On the same machine with pandas 3.1.1, converting an already
loaded 50,000-frame, two-channel digital chunk took a median 0.11 ms and
0.77 MiB peak Python allocation as a plain integer DataFrame. Pandas nullable
`Int64` took 0.49 ms and 1.73 MiB across 20 runs. This is a noticeable
conversion cost, but small in absolute terms relative to reading the chunk.

## Boundary still to test

Source-segment provenance no longer travels through the write model; a boolean
selects flattened write preparation. `init_value` and `checksum` still travel
as encoder fields because the header writer needs them. `Record.wrsamp` and the
model now share the function that writes checked header and signal files,
including checksum handling and overwrite warnings. The model still invokes
`Record._prepare_flattened_write` on its own fields, and its inherited encoder
mixins still access dynamic Record-style attributes. Those dependencies must
be replaced by encoders that accept explicit channel specs, frames, and values.

The read path still constructs a `Record` before `SignalRead`, and
`SignalRead` retains that object for conversions and source provenance. The
writer no longer constructs an adapter, but this is not yet the single model
built by readers and consumed directly by writers. Mutable `Record` writes
still consult read provenance while resolving skew at the conversion boundary.
The explicit alignment choice remains necessary because arrays can be edited.

The intended next encoder step is to prepare explicit record fields, channel
specifications, frame counts, and digital arrays at one boundary. Header
validation and serialization and `.dat` encoding should consume those inputs
without looking up dynamic `Record` attributes. Both `Record.wrsamp` and the
modern writers should call those functions after their respective preparation
steps. This would let `_WriteModel` drop the encoder mixins and its copied
Record-style field lists. The same byte comparisons, edit tests, and benchmark
must pass again before treating that design as evidence for #749.

## Working hypothesis for #744 and #749

Keep `Record` as the mutable compatibility object. Its parallel lists can
continue to support edits such as `record.sig_name[0] = "ECG"`; converting its
*current* fields at the write boundary works across the tested edits and does
not copy the sample array. Do not add another mutable metadata object to
`Record`. The private model should own grouped channel entries and storage
details. Counts and name lists for a future modern result can be derived from
those entries, with legacy lists projected only when a `Record` is requested.

Use one modern selected read result. `SignalRead` is the closest public shape:
it already represents exactly one kind and layout, and the masked tests show
that it can preserve segment-specific missing samples. Removing its hidden
`_record` requires moving conversion and provenance data into the private model
first. Keep the PR in draft until that reader boundary and an explicit encoder
are tested. The inheritance-based writer shows behavioral parity, but does not
yet answer whether the shared model can replace the dynamic Record field
dependencies. Neither the public result type nor masked arrays are stable yet.
