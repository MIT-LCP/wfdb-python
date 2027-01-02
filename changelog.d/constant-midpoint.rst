**Keep the midpoint finite when normalizing a constant signal**
  With wide bounds such as -3e38 and 3e38 supplied as NumPy float32 values,
  ``normalize_bound`` now maps a constant signal to zero instead of infinity.
