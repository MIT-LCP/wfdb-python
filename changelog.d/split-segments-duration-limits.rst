**Use the units of NumPy time limits in split_segments**
  ``max_gap`` and ``max_duration`` now accept ``numpy.timedelta64`` scalars with
  fixed-length units. Previously a nanosecond count could be read as seconds.
