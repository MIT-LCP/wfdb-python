**Read and write headers faster**
  ``read_header``, ``read_record`` and ``write_signals`` no longer look up each
  header field in a pandas DataFrame. Reading a 12-signal header takes about an
  eighth of the time, and the gain grows with the number of signals. The
  results are unchanged.
