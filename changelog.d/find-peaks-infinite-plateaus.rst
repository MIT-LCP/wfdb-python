**Detect flat peaks at infinity in find_peaks**
  ``find_peaks`` now detects flat tops at positive infinity and flat bottoms
  at negative infinity without an invalid subtraction. Missing samples
  (NaN) still separate peaks.
