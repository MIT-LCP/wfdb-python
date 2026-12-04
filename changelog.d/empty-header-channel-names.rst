**Report missing channel names on empty headers**
  ``read_signals`` now gives a clear ``ValueError`` when
  ``missing_channels="ignore"`` selects no channel from a header with no
  signal lines, instead of raising an internal ``TypeError``.
