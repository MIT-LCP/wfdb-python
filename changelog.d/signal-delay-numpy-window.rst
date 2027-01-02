**Respect NumPy time units in signal delay windows**
  ``signal_delay`` and ``signal_delay_record`` now accept a ``numpy.timedelta64``
  with a fixed-length unit for ``window``. Previously, a window in nanoseconds
  could be read as that many seconds, hiding changes in the delay.
