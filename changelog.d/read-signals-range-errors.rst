**Use modern range names in multi-segment signal-read errors**
  ``read_signals`` now reports ``start`` and ``stop`` when a multi-segment
  selection is out of bounds. ``read_signals`` and ``read_record`` also use
  accurate record-length wording consistent with ``read_segments``.
