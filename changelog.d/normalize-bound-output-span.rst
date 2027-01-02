**Fix normalize_bound with a large output span**
  ``normalize_bound`` now scales float16 and float32 signals in float64 when
  the difference between the output bounds overflows the signal's dtype.
