**Avoid false peaks across gaps in find_peaks**
  ``find_peaks`` could combine slopes on opposite sides of missing samples
  (NaN) into a single flat peak. It now treats each gap as a break in the
  signal.
