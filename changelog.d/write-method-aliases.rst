**Add path-first write methods for records and annotations**
  ``Record.write(path, ...)`` and ``Annotation.write(path, ...)`` use the
  corresponding ``write_record`` and ``write_annotations`` functions. The
  existing ``wrsamp`` and ``wrann`` methods retain their behavior.
