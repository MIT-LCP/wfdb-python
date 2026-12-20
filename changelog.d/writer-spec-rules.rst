**Reject record names, units, gains and comments that the WFDB specification does not allow**
  Writing a record or annotation file now rejects a record name that is
  longer than 50 characters, contains characters other than ASCII letters,
  digits, underscores and hyphens, or starts with a hyphen, as the WFDB
  specification requires. Segment names follow the same rule; before,
  any segment name was accepted. ``wrsamp`` and ``Record.wrsamp`` also
  reject empty units and ADC gains that are infinite or NaN, and comments
  that contain tabs or line breaks, which were previously written so that
  the rest of the comment became a separate, invalid header line. The
  error for an invalid record name passed to ``wrsamp`` is now a
  ``ValueError``.
