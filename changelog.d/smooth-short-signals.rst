**Return one value per sample from smooth**
  ``smooth`` in ``wfdb.processing.basic`` returned ``max(len(signal),
  window_size)`` values, so a window longer than the signal gave a result longer
  than the input. It now returns ``len(signal)`` values. The result is unchanged
  for a window of at most the signal length. ``correct_peaks`` no longer raises a
  ``ValueError`` when ``smooth_window_size`` exceeds the signal length.
