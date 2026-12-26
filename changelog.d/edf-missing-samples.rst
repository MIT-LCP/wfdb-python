**Write missing samples as -32768 in wfdb_to_edf**
  ``wfdb_to_edf`` now writes missing samples as -32768 for every signal
  format, as ``mit2edf`` does. In formats such as 80 and 212, they were
  written as the lowest digital value and could not be told apart from
  ordinary samples. Records in formats 24 and 32 with missing samples
  raised a ``ValueError``.
