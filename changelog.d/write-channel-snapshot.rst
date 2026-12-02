**Keep channel metadata aligned while writing records**
  ``write_record`` validates and captures per-channel metadata before writing.
  Per-channel fields may now be supplied as aligned tuples or NumPy arrays.
  Expanded writes now use the default of one sample per frame when an entry
  in ``samps_per_frame`` is omitted.
