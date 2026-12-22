**Write .wav files for records with a fractional sampling frequency**
  ``wfdb_to_wav`` raised ``struct.error`` for a record whose sampling
  frequency is not a whole number, such as ``sample-data/drive02`` (15.5 Hz).
  It now rounds the sampling frequency to the nearest whole number in the
  .wav file, as WFDB's ``mit2wav`` does, and the header written with
  ``write_header=True`` keeps the exact value. A sampling frequency that
  rounds to 0 Hz raises a ``ValueError``.
