**Name selected signal records RecordData**
  ``read_signals`` now returns a ``RecordData`` object. ``SignalRead`` remains
  a deprecated alias for the same class in this release; accessing the alias
  through ``wfdb`` or ``wfdb.io`` warns, while reading records does not. Old
  pickles still load through their historical class path, and new pickles
  store the ``RecordData`` class name.
