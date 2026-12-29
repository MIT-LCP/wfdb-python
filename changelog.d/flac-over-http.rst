**Read FLAC records from HTTP and S3 URLs**
  Reading a record with FLAC signal files, such as those of the MIMIC-IV
  Waveform Database, from an ``https://`` or ``s3://`` URL no longer fails with
  a ``FileNotFoundError`` or ``TypeError``.
