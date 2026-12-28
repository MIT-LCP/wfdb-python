**Detect beats with XQRS when learning fails**
  ``XQRS`` converted its default and minimum thresholds from mV to the wrong
  scale, which made them far too high at high sampling frequencies. When
  learning failed or was turned off, a 1000 Hz ECG could give no beats at all.
  ``qrs_thr_init`` and ``qrs_thr_min`` now mean about the same amplitude at
  every sampling frequency. If you set either of them yourself, the same value
  now gives a different effective threshold.
