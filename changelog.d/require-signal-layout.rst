**Require an explicit layout for signal values**
  ``read_signal_values`` now requires ``layout="uniform"`` or
  ``layout="expanded"`` so reading multi-frequency data cannot silently
  choose averaging or full-resolution samples.
