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
  and every sample-data header in digital uniform mode. Of 144 cases, 118 wrote
  files;
  every file was byte-identical. The other 26 cases failed in both versions
  for the same stated reason (for example, unsupported format 310 or a layout
  header with no samples). The script lists each case and reason.
- A model converted after edits sees current channel names and values. Its
  arrays share storage with the source, so conversion makes no full value
  copy. The existing tests cover in-place edits, replacement, channel removal,
  changed skew, short raw reads, copy, deepcopy, and pickle.
- A masked digital array with no gaps uses `np.ma.nomask` and shares its data
  with the encoder. A masked gap is recoded to the *target* format's marker;
  filling it first writes the filled value. A valid value colliding with the
  marker, or outside the target range, fails before a file is made.
- `np.asarray`, `.data`, and SciPy `filtfilt` drop a digital mask. Pandas
  nullable integers preserve it, including across chunk boundaries. NumPy
  masked reductions respect it, but a reduction after `np.asarray` does not.
  Bare arrays therefore need an explicit missing policy in `write_signals`.
- A format 16 segment followed by format 212 exposes a specific read bug:
  the flattened digital record reports format 16, but the second segment's
  missing marker stays `-2048`. `SignalRead.to_physical()` treats that value as
  real, while a direct physical read returns NaN. A mask must be established
  from each segment before flattening; looking for the final format's marker
  cannot recover it.

## Repeatable benchmark

Run from this checkout with the same Python environment in both worktrees:

```sh
python scripts/compare_write_model.py /path/to/v5.15.0 /path/to/prototype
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

| Version | Runs | Time median (range), ms | Python MiB | RSS MiB |
| --- | ---: | ---: | ---: | ---: |
| 5.15.0 | 10 | 21.63 (21.15–22.23) | 31.775 | 121.72 |
| Prototype | 10 | 21.42 (21.01–21.85) | 31.774 | 121.67 |

The measured difference is well within 10%. This checks the no-gap path;
it does not predict the cost of masks or nullable DataFrames when gaps exist.

## Boundary still to test

The read path still constructs a `Record`, and the encoder still accepts a
`Record` adapter. This prototype proves that one conversion from the *current*
mutable fields can preserve existing writes, but it does not yet prove a
single model built by readers and consumed directly by the encoder. The
read-side experiment must capture missing positions while decoding each
segment, preserve them through flattening and conversion, and measure
nullable DataFrame chunks. The encoder can then be changed to consume the
model without an adapter.

The current evidence supports keeping `Record` as the legacy mutable type and
using one model-backed modern read result. `SignalRead` is the closest public
shape, but its hidden `_record` must be removed before it can be that result.
The final choice for #744 and #749 should follow the read-side experiment.
Masked arrays remain a candidate because the explicit policy for bare digital
arrays can catch mask loss, but they are not yet the public contract.
