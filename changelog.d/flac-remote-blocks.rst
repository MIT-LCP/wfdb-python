**Read parts of remote FLAC files with smaller requests**
  Reading a short window of a record with FLAC signal files from an
  ``https://`` URL or cloud storage no longer downloads 5 MB or more of each
  file. HTTP servers without range requests now work for FLAC files of any
  size, by downloading the whole file, and a failed download raises its own
  error instead of a ``LibsndfileError``.
