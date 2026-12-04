**Clarify multi-segment read errors**
  ``read_signals`` now raises ``ValueError`` when a variable-layout selection
  has no channels in the requested range. Previously a uniform read printed a
  message and returned an empty result, while an expanded read raised
  ``IndexError``. It also identifies the channel and differing field when
  segment calibration or storage fields prevent a combined digital read.
