**Add an opt-in signal values reader**
  ``read_signal_values`` requires ``layout="uniform"`` or
  ``layout="expanded"`` and returns one physical or digital signal
  representation with a snapshot of the returned record view. Expanded layout
  preserves every sample of multi-frequency signals; uniform layout averages
  them to one value per frame. Conversions return a new view. The result can
  write a selected view to a new record path, and an adapter provides access
  to the existing WFDB writer.
