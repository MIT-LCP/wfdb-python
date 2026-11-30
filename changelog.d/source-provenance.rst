**Expose source provenance on loaded records**
  ``Record`` and ``MultiRecord`` now provide read-only ``source_header`` and
  ``source_selection`` views after a signal read. The header describes the
  original WFDB source, while the selection records source frame and channel
  coordinates. They remain independent of edits to the returned record and
  are ``None`` for in-memory or unpickled records.
