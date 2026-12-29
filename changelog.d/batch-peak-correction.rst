**Speed up peak correction on long recordings**
  ``correct_peaks`` now searches groups of peaks together, limiting the number
  of samples copied at a time. Peaks near either end of the signal still use
  the available part of the search window.
