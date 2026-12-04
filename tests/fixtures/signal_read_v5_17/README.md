These five `SignalRead` pickles were created from tag `v5.17.0` (commit
`9a4bc60`) using Python 3.11, NumPy 1.26.4, and pickle protocol 4. They cover
both signal kinds and layouts, plus a flattened multi-segment read. Run
`generate.py` from the root of a v5.17.0 checkout with that checkout's `src`
on `PYTHONPATH` to regenerate them.

The old `Record` inside each pickle lost its source provenance when saved.
Tests therefore expect the source header and selection to remain absent after
loading in a newer version.
