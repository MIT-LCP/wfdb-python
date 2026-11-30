**Validate channel counts before legacy record writes**
  ``Record.wrsamp`` now reports mismatches between its selected signal array,
  ``n_sig``, and retained per-channel header fields before conversion or file
  creation. This replaces NumPy broadcasting errors for sliced arrays with a
  message identifying the fields that need updating.
