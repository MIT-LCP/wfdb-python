**Require explicit alignment when writing skewed signals**
  ``write_record``, ``Record.write``, and ``SignalRead.write`` now require
  ``signal_alignment="aligned"`` or ``"raw"`` when any channel has nonzero
  skew. This changes the implicit write behavior introduced in 5.14.0 and
  prevents silent corruption after signal arrays are edited. ``wrsamp``
  retains its legacy behavior.
