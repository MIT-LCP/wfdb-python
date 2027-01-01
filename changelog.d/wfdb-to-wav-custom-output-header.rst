**Fix wfdb_to_wav headers for custom output files**
  ``wfdb_to_wav`` with ``write_header=True`` and a custom ``output_filename`` now
  writes the header next to the .wav file and refers to that file. Previously,
  the header was written to the current directory under the name of the input
  record and referred to the default .wav file. A custom name that is not a
  valid record name now raises ValueError before anything is written.
