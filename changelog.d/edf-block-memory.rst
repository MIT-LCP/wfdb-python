**Reduce memory use when writing EDF files**
  ``wfdb_to_edf`` now assembles and writes one data block at a time, reducing
  peak memory use for long recordings.
