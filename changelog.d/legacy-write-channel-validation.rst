**Validate channel counts before legacy record writes**
  ``Record.wrsamp`` now reports mismatches between its selected signal array,
  ``n_sig``, and retained per-channel header fields before conversion or file
  creation. This replaces NumPy broadcasting errors for sliced arrays with a
  message identifying the fields that need updating. Some mismatches that
  previously raised ``IndexError`` now raise ``ValueError``. An unset ``n_sig``
  also raises a clear ``ValueError`` instead of a later ``TypeError``.
