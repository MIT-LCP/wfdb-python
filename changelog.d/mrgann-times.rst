**Fix start_ann and end_ann times in mrgann**
  ``mrgann`` now rounds times to the nearest sample instead of truncating them,
  so 0.29 seconds at 100 Hz is sample 29, not 28. A string of 3600 seconds or
  more, such as ``"3700"``, no longer raises an error.
