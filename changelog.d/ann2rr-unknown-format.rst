**Reject an unrecognised format in ann2rr**
  ``processing.ann2rr`` read any value of ``format`` other than ``'s'``,
  ``'m'`` or ``'h'`` as a request for sample intervals, so a mistyped format
  returned samples without an error. It now raises a ``ValueError``. WFDB's
  ``ann2rr`` also accepts ``t``, which prints the time at the end of each
  interval rather than the interval itself; that is still not supported here,
  and is now reported rather than ignored.
