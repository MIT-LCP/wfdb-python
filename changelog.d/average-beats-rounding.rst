**Fix annotation rounding in average_beats**
  ``average_beats`` could center a window one sample too early when an
  annotation fell halfway between samples at a different sampling frequency.
