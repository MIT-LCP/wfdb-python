**Include R-R intervals equal to the filter limits**
  ``calc_rr`` and ``calc_mean_hr`` now keep intervals equal to ``min_rr`` or
  ``max_rr``. Previously, if all intervals equaled a limit, ``calc_rr`` returned
  an empty array and ``calc_mean_hr`` returned zero.
