**Round smoothed frames to the nearest sample**
  Uniform reads of multi-frequency records now match WFDB C low-resolution
  mode: digital frame averages are rounded to the nearest integer, with exact
  ties rounded up, instead of truncated toward zero. This also changes
  physical reads derived from those digital values by up to one ADC unit.
