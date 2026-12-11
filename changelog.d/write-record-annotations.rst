**Write annotation files with a record**
  ``write_record``, ``Record.write``, ``RecordData.write`` and
  ``write_signals`` have a new ``annotations`` argument, a mapping of annotator
  names to ``Annotation`` objects, such as ``{"atr": annotation}``. The
  annotation files are written with the record, into the archive when the
  path ends in ``.wfdb``, so a record and its annotations can now be stored
  in one archive with these functions. Every annotation is checked before
  any file is written. Annotations that all lie outside the written record,
  such as those of a selection read without ``relative_samples=True``, raise
  ``ValueError``.
