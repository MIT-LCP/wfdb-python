**Fix normalization of wide floating-point ranges**
  ``processing.normalize_bound`` now scales finite signals whose range
  exceeds the largest value of their floating-point dtype. Previously,
  these signals returned ``nan`` for every sample.
