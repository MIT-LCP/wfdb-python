# Private read/write model prototype

This is an experiment for #852, #857, #744, and #749. It makes no public
result-type change. The current modern writers convert the current mutable
`Record` fields into `_WriteModel` immediately before writing. The model holds
one immutable per-channel field snapshot and references the selected sample
array. It resolves skew before creating a short lived `Record` adapter for the
existing encoder. The adapter has no `_applied_skew` or `_read_skew` history.
`SignalRead.write` now takes the same path without deep-copying its sample
arrays.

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
python scripts/compare_write_model.py /path/to/v5.15.0 /path/to/prototype
python scripts/compare_write_model.py --masked /path/to/pre-encoder /path/to/prototype
```

The benchmark reads all 650,000 frames of `sample-data/100skew` as digital,
uniform, aligned values, then writes them with
`signal_alignment="aligned"`. Ten runs per version alternate checkouts, each
in a fresh process and destination directory. Measurements below were taken on
macOS 15.7.3, Apple Silicon, Python 3.11.13, and NumPy 2.4.6. Baseline is
tag `v5.15.0` (`eb38177`); the candidate is this branch. Times cover read
and write. `tracemalloc` starts immediately before reading. Peak RSS includes
interpreter and import memory, so it is noisier than the Python allocation
measurement. Memory columns show medians of each run's peak.
"Record" means `read_record`/`write_record`; "Signals" means
`read_signals`/`SignalRead.write`.

| Path | Version | Time ms (range) | Python MiB | RSS MiB |
| --- | --- | ---: | ---: | ---: |
| Record | 5.15.0 | 21.85 (21.28–22.43) | 31.775 | 121.90 |
| Record | Prototype | 21.72 (21.25–32.67) | 31.774 | 123.17 |
| Signals | 5.15.0 | 18.11 (17.78–19.70) | 41.685 | 134.22 |
| Signals | Prototype | 19.56 (19.00–21.78) | 42.924 | 137.05 |

The median time and memory differences are within 10%. This checks the no-gap
path; it does not predict the cost when gaps exist. One candidate `Record`
time is an outlier, so medians are more informative than maxima here.

For nullable DataFrames, run `scripts/benchmark_nullable_dataframe.py` with
`PYTHONPATH=src`. On the same machine with pandas 3.1.1, converting an already
loaded 50,000-frame, two-channel digital chunk took a median 0.11 ms and
0.77 MiB peak Python allocation as a plain integer DataFrame. Pandas nullable
`Int64` took 0.49 ms and 1.73 MiB across 20 runs. This is a noticeable
conversion cost, but small in absolute terms relative to reading the chunk.

## Boundary still to test

Source-segment provenance no longer travels through the write model; a boolean
selects the existing flattened write path. The legacy encoder still needs
`init_value` and `checksum`, which the model now carries separately as
per-channel encoder fields. Dropping those fields makes direct
`SignalRead.write` fail because the existing encoder requires `init_value`.

The read path still constructs a `Record` before `SignalRead`, and the encoder
still accepts a short lived `Record` adapter. This prototype proves that one
conversion from the *current* mutable fields can preserve existing writes,
and that per-segment missing masks can survive the tested read paths. It does
not yet prove a single model built by readers and consumed directly by the
encoder. The next step is to move the captured fields and mask into one
private model that owns `SignalRead`'s data without a hidden `_record`, then
change the encoder to consume that model without an adapter. That step also
needs to resolve skew inside the model conversion instead of calling
`Record._declare_signal_alignment`, and remove the remaining encoder-specific
fields from the shared model when the direct encoder path is ready.

The current evidence supports keeping `Record` as the legacy mutable type and
using one model-backed modern read result. `SignalRead` is the closest public
shape, but its hidden `_record` must be removed before it can be that result.
The final choice for #744 and #749 should follow that direct model path.
Masked arrays remain a candidate because the explicit policy for bare digital
arrays can catch mask loss, but they are not yet the public contract.
