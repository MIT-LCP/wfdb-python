**Fix annotation selection in sigavg**
  ``processing.sigavg`` now selects beats by WFDB code by default. Explicit
  ``ann_type`` symbols can also select non-beat markers such as T-wave peaks,
  even when annotations share a sample. Time limits round to the nearest
  sample and an explicit ``stop_time`` is exclusive. The default includes the
  last annotation. With ``pn_dir``, the signal and annotations now come from
  the same source.
