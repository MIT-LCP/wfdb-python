# WFDB for Python

Read, write, plot, and process physiologic waveforms and annotations with
Python. WFDB works with local files and records hosted on
[PhysioNet](https://physionet.org/), so you can move from a published dataset
to NumPy arrays in a few lines of code.

[![PyPI](https://img.shields.io/pypi/v/wfdb)](https://pypi.org/project/wfdb/)
[![Docs](https://img.shields.io/badge/docs-online-blue)](https://wfdb.readthedocs.io/)

![ECG](https://raw.githubusercontent.com/MIT-LCP/wfdb-python/main/demo-img.png)

## Install

WFDB requires Python 3.11 or newer. Install it from PyPI:

```sh
pip install wfdb
```

If you use [uv](https://docs.astral.sh/uv/), run `uv add wfdb` instead. On
some systems, the `soundfile` dependency also needs a separate installation
of `libsndfile`; see the
[soundfile installation notes](https://pypi.org/project/soundfile/).

## Quick start

Read ten seconds of ECG and its beat annotations from the
[MIT-BIH Arrhythmia Database](https://physionet.org/content/mitdb/):

```python
import wfdb

record = wfdb.read_record("physionet://mitdb/1.0.0/100", layout="uniform", stop=3600)
annotation = wfdb.read_annotations("physionet://mitdb/1.0.0/100.atr", stop=3600)

print(record.metadata.fs)  # Sampling frequency: 360 Hz
print([channel.name for channel in record.metadata.signals])  # ['MLII', 'V5']
print(record.signals.values.shape)  # (3600, 2): samples x channels
print(annotation.sample_indices[:5])  # First five annotation positions

wfdb.plot_wfdb(
    record=record.to_legacy_record(), annotation=annotation, title="Record 100"
)
```

The `physionet://` URI reads data from PhysioNet. For local files, pass the
record stem to `read_record` and the annotation filename to `read_annotations`:

```python
record = wfdb.read_record("path/to/record", layout="uniform")
annotation = wfdb.read_annotations("path/to/record.atr")
```

`record.signals.values` is a NumPy array of signals in physical units. Use
`kind="digital"` with `read_record` for digital values, including a mask for
missing samples. `read_record` returns a `RecordData` with fixed metadata and
editable signal values. `rdrecord` remains available when you need a mutable
legacy `Record`.
`plot_wfdb` currently takes a legacy `Record`, so the plotting call converts
at that boundary. Annotations provide sample positions, symbols, and other
label information. If you are upgrading from 5.x, see the
[6.0 migration guide](https://wfdb.readthedocs.io/en/latest/migration.html).

## Write a record

Create a WFDB header and signal file from a NumPy array:

```python
import numpy as np
import wfdb

signal = np.array([0.0, 0.2, 0.0, -0.2])[:, None]
wfdb.write_signals(
    "example",
    signal,
    fs=250,
    kind="physical",
    formats="16",
    channel_names=["ECG"],
    units=["mV"],
)
```

This writes `example.hea` and `example.dat` in the current directory. See
[`write_annotations`](https://wfdb.readthedocs.io/en/latest/io.html#wfdb.io.write_annotations)
to write annotations.

## Check records before sharing

Check a local record or dataset directory for common WFDB file problems:

```sh
wfdb check path/to/record.hea
wfdb check path/to/dataset
```

The command checks `.hea` files and `.wfdb` archives, including header syntax,
record names, referenced signal and segment files, and the first signal frame.
It reports the affected file and exits with status 1 when it finds a problem.
Other files in the dataset, such as PDFs and CSVs, are ignored. This is a
preflight check; it does not read every sample or validate annotations.
See the [record checking documentation][record-checking] for the Python
`check_record()` and `check_dataset()` functions.

[record-checking]: https://wfdb.readthedocs.io/en/latest/io.html#checking-wfdb-records

## What else can you do?

- **Work with remote data:** Use a `physionet://` URI for PhysioNet or a
  complete HTTP URL for another server. Supported cloud URIs include `s3://`
  and `gs://` when the corresponding `fsspec` backend is installed. The older
  `pn_dir` argument still works with legacy readers such as `rdrecord` and
  `rdann`, but is deprecated. Newer readers require a complete path or URI.
- **Find local records:** Use `find_record()` with an ordered list of
  directories, or `wfdb_search_path()` to read local directories from the
  `WFDB` environment variable. See the
  [source location guide](https://wfdb.readthedocs.io/en/latest/io.html#source-locations).
- **Use WFDB archives:** Read local `.wfdb` archives containing a record and
  its annotations. See the
  [archive documentation](https://wfdb.readthedocs.io/en/latest/io.html#wfdb-archives).
- **Analyze signals:** Use the
  [processing tools](https://wfdb.readthedocs.io/en/latest/processing.html)
  for tasks such as resampling and QRS detection.
- **Convert formats:** See the
  [conversion guide](https://wfdb.readthedocs.io/en/latest/convert.html)
  for supported waveform formats.

WFDB-Python follows the open
[WFDB specifications](https://github.com/wfdb/wfdb-spec/). It is inspired by
the original [WFDB Software Package](https://physionet.org/content/wfdb/),
but its Python API is documented separately. The
[WFDB project website](https://wfdb.io/) introduces the format and the
other WFDB implementations.

## Documentation and help

The [documentation](https://wfdb.readthedocs.io/) covers the full
[I/O API](https://wfdb.readthedocs.io/en/latest/io.html),
[plotting](https://wfdb.readthedocs.io/en/latest/plot.html), and
[processing](https://wfdb.readthedocs.io/en/latest/processing.html). The
[demo notebook](https://github.com/MIT-LCP/wfdb-python/blob/main/demo.ipynb)
is an offline walkthrough using bundled sample data. Report bugs or request
features in the
[issue tracker](https://github.com/MIT-LCP/wfdb-python/issues).

## Contributing and citing

See [DEVELOPING.md](https://github.com/MIT-LCP/wfdb-python/blob/main/DEVELOPING.md)
for setup, testing, and contribution guidance. If you use WFDB-Python in
research, please cite its
[PhysioNet publication](https://physionet.org/content/wfdb-python/).
