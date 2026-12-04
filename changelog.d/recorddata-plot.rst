**Plot RecordData directly**
  ``RecordData.plot(...)`` now plots selected physical or digital values and
  optional annotations without converting to a legacy ``Record``. The existing
  ``plot_wfdb`` function also accepts ``RecordData``. Masked digital samples
  appear as gaps, including for format 8. Channel labels retain their unit
  separator when annotations name additional channels.
