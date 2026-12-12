**Select beats by annotation code in sigavg**
  ``processing.sigavg`` now distinguishes beats from waveform markers even
  when they share a sample. It checks each annotation's WFDB code and
  includes the last beat without rounding its time down at the default stop.
