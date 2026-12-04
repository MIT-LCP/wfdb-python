**Clarify multi-segment read errors**
  ``read_signals`` now raises ``ValueError`` when a variable-layout selection
  has no channels in the requested range, in either layout. It also identifies
  the channel and differing field when segment calibration or storage fields
  prevent a combined digital read.
