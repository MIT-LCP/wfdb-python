**Expose source provenance on loaded records**
  ``Record``, ``MultiRecord``, and ``SignalRead`` now provide read-only
  ``source_header``, ``source_signal_header``, and ``source_selection`` views
  after a signal read. These describe the original header, the header defining
  channel indices, and the selected source frame and channel coordinates.
  Copies retain them, while in-memory and unpickled records return ``None``.
