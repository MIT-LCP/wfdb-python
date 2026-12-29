**Fix filter gain with NumPy frequencies**
  ``get_filter_gain`` now evaluates the requested frequency without overflowing
  narrow NumPy integers or rounding the angular frequency to single precision.
