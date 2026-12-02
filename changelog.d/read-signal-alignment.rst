**Use the same alignment vocabulary for reading and writing**
  ``read_record`` and ``read_signals`` now accept
  ``signal_alignment="aligned"`` (the default) or ``"raw"`` in place of
  ``ignore_skew``. This changes their recently released signatures; legacy
  ``rdrecord`` retains ``ignore_skew``. The names match the alignment
  choices on ``write_record`` and ``Record.write``.
