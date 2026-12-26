**Reject events without an onset or with a negative onset or duration in csv2ann**
  ``csv2ann`` now raises a ``ValueError`` that gives the row. Such events used
  to be dropped, moved to sample 0 or given a negative sample. An empty description now gives an empty
  ``aux_note`` instead of ``nan``.
