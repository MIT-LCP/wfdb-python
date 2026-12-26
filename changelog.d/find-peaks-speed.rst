**Speed up find_peaks**
  ``find_peaks`` now pairs the two sides of each flat peak with NumPy
  instead of a Python loop, and is about 20 times faster. The peaks
  found are unchanged.
