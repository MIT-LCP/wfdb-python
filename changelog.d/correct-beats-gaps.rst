**Reduce memory use when correcting beats**
  ``processing.correct_beats`` now uses only the samples bordering gaps to
  interpolate missing values, reducing peak memory on long recordings.
