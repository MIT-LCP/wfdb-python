**Fix ann2rr for annotation files without a sampling frequency**
  ``ann2rr`` now returns sample intervals for an annotation file with no
  header or time resolution, as WFDB's ``ann2rr`` does, instead of raising a
  ``TypeError``. Times in seconds, minutes or hours, and ``start_time`` and
  ``stop_time``, raise a ``ValueError`` that says the sampling frequency is
  missing.
