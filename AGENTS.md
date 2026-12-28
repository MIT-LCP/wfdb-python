# AGENTS.md

WFDB-Python is a library for reading, writing and processing physiologic signals and annotations in the WFDB format. See [DEVELOPING.md](DEVELOPING.md) for the full contributor guide.

## Layout

- `src/wfdb/`: the package (`io`, `plot`, `processing`)
- `tests/`: pytest tests, which read sample files from `sample-data/` relative to the repository root, so run them from there
- `docs/`: Sphinx documentation, including the changelog in `docs/changes.rst`
- `changelog.d/`: changelog entries for the next release, one file per change

## Commands

The project uses [uv](https://docs.astral.sh/uv/). `uv run` installs the `dev` dependency group automatically.

```sh
uv run pytest                     # all tests
uv run pytest -m "not network"    # only tests that work offline
uv run pytest -n auto             # in parallel
uv run ruff format .              # format
uv run ruff check .               # lint
uv run --only-group docs make -C docs html SPHINXOPTS="-W --keep-going"
```

## Conventions

- Format and lint with Ruff before committing. Lines (including docstrings and comments) are at most 88 columns.
- Docstrings use the numpy style. Start the docstring directly after the opening quotes with a summary that fits on one line, followed by a blank line and the details (if any).
- The docs build treats warnings as errors, so check it after changing a docstring.
- Tests are plain pytest functions or classes (no `unittest`). Tests that need PhysioNet are marked `network` and are skipped if PhysioNet cannot be reached. Where possible, a test has a `local` variant and a `physionet` variant through the `source` fixture.
- New code, tests, examples and docstrings use the current API: `read_record`, `read_segments`, `read_header`, `read_annotations`, `write_signals`, `write_record`, `write_segments` and `write_annotations`, with `start` and `stop`, complete paths or `physionet://` URIs, and `RecordData` (`record.signals.values`, `record.metadata`). Use the legacy names (`rdrecord`, `rdsamp`, `rdann`, `wrsamp`, `wrann`, `pn_dir`, `sampfrom`, `sampto`, `p_signal`, `sig_name` and so on) only in tests of the legacy API itself. `docs/migration.rst` lists the replacement for each one. Ruff flags calls to the legacy functions (rule `TID251`), and `tests/test_docstring_examples.py` checks the examples in the API reference.
- Add a changelog entry for user-visible changes as a new file in `changelog.d/` (see `changelog.d/README.rst`), not in `docs/changes.rst`.
- The version is set in `pyproject.toml` only. Do not bump it as part of a feature or fix.
- Commits that only reformat code are listed in `.git-blame-ignore-revs`.
