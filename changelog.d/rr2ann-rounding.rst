**Match WFDB C rounding and interval filtering in rr2ann**
  ``rr2ann`` now rounds halves up (``np.floor(x + 0.5)``) instead of to
  even, matching WFDB's ``rr2ann`` and the rest of ``wfdb.processing``.
  When ``as_time`` is ``False``, zero and negative intervals (and their
  symbols) are skipped rather than written as duplicate or earlier
  annotations. Plain sequences are also accepted as ``rr_array``.
