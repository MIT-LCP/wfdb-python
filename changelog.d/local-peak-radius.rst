**Handle NumPy integer radii in local peak searches**
  ``find_local_peaks`` now avoids overflow when computing window bounds
  with unsigned or narrow integer radii. A radius larger than the signal
  no longer requires a correspondingly large filter.
