**Write checksums, comments and annotation numbers as the WFDB specification gives them**
  Checksums are now written and computed as signed 16-bit integers (-32768
  to 32767), as the WFDB specification and WFDB C give them. ``wrsamp`` and
  ``Record.wrsamp`` previously wrote values from 0 to 65535, and a record
  that declares a checksum in that form is now rewritten with the signed
  form. Checksums that WFDB Python computes for a selected range of a
  record, such as ``rdrecord(..., sampfrom=...)``, are also signed. Both
  forms are equal modulo 65536, which is how WFDB C and WFDB Python compare
  them, so files written before still read without checksum errors.

  Comments are now written directly after the ``#``, as in ``#Age: 58``,
  rather than after ``# ``, so other software reads them without a leading
  space. Comments are read as before: one space after the ``#`` is
  removed. A comment that starts with a space therefore loses that space
  when it is written and read back.

  ``wrann`` accepts annotation numbers (``num``) from -128 to 127, which the
  annotation file stores as signed 8-bit integers. It previously rejected
  negative numbers.
