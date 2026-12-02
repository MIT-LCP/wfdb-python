**Keep channel metadata aligned while writing records**
  ``write_record`` validates and captures per-channel metadata before writing.
  Expanded writes now use the default of one sample per frame when an entry
  in ``samps_per_frame`` is omitted.
