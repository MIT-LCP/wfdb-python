**Raise ValueError for an unsupported digital read resolution**
  ``read_record``, ``read_signal_values``, and ``rdrecord`` now raise
  ``ValueError`` when the requested digital dtype is too narrow for the
  signal's source dtype.
