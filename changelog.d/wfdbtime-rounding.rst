**Round wfdbtime times to the nearest sample**
  ``wfdbtime`` now rounds elapsed and absolute times to the nearest sample
  instead of truncating them, so 0.175 seconds at 360 Hz gives sample 63
  instead of 62.
