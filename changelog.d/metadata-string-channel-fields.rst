**Reject strings as channel lists in record metadata**
  ``Record.metadata.signals`` now returns ``None`` when a per-channel field
  is a string, instead of treating its characters as separate channels.
