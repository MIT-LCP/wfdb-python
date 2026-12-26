**Fix the window of offsets that sigavg averages over**
  ``sigavg`` built its window by stepping through floating-point times, so
  whether the offset at the end of the window fell inside it depended on
  rounding error. At 360 Hz the default window had 37 offsets instead of 36,
  and at 128 Hz a window of -0.04 to 0.04 seconds had 11 instead of 10. Each
  end of the window is now rounded to the nearest sample before the offsets
  are counted. A window that rounds to no samples at the record's sampling
  frequency is now reported, instead of being averaged over no offsets.
