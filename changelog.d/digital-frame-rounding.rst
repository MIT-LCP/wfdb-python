**Round smoothed digital frames to the nearest sample**
  Digital ``smooth_frames`` reads now match WFDB C low-resolution mode:
  averages are rounded to the nearest integer, with exact ties rounded up,
  instead of truncated toward zero.
