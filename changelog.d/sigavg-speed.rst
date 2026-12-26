**Average waveforms faster in sigavg**
  ``sigavg`` now adds up all beats at once for each position in the window,
  instead of one sample at a time. Averaging 36,000 beats of a two-signal
  record takes about 0.06 seconds instead of 0.8. The results are unchanged.
