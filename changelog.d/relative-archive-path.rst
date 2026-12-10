**Fix relative archive paths in the record writers**
  ``write_record``, ``Record.write``, ``RecordData.write`` and
  ``write_signals`` wrote an archive given by a relative path in a
  subdirectory with the same name: ``out/copy.wfdb`` was written to
  ``out/out/copy.wfdb``. It is now written to ``out/copy.wfdb``.
