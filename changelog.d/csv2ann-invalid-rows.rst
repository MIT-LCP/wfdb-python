**Reject events without an onset or with a negative duration in csv2ann**
  ``csv2ann`` now raises a ``ValueError`` that gives the row. Such events used
  to be dropped or moved to sample 0. An empty description now gives an empty
  ``aux_note`` instead of ``nan``.
