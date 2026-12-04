**Make read_record return RecordData in 6.0**
  ``read_record`` now returns a ``RecordData`` with one selected signal form,
  fixed metadata, editable arrays, and source provenance. Use ``read_segments``
  for uncombined segments. ``read_signals`` and the public ``SignalRead``
  aliases are removed; ``wfdb.io.signal_values.SignalRead`` remains for old
  pickles. Errors for removed names and the old ``combine_segments`` argument
  name their replacements. The mutable ``Record`` and ``MultiRecord`` remain
  available through ``rdrecord``. See the migration guide for code changes.
