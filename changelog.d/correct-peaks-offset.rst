**Fix correct_peaks near the ends of signals with an offset**
  ``correct_peaks`` no longer moves peaks within half a smoothing window of the
  start or end of the signal toward that end when the signal has an offset, such
  as blood pressure.
