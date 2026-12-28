**Delineate ECGs with missing samples**
  ``delineate`` replaced missing samples with zeros. Unless the signal around
  a gap was close to zero, that put a step at each end of the gap, which could
  be marked as a wave or move the boundaries of the waves next to it. Gaps are
  now interpolated, and waves with a peak or boundary inside one are left out.
