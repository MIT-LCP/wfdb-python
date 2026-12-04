**Use modern range names in multi-segment signal-read errors**
  ``read_signals`` now reports ``start`` and ``stop`` when a multi-segment
  selection is out of bounds, matching its public arguments and single-segment
  behavior.
