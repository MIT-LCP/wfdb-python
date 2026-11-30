**Add a readable samples-per-frame alias**
  ``Record`` now exposes ``samples_per_frame`` as a mutable alias for
  ``samps_per_frame`` and accepts it as a constructor keyword. The two names
  share one list. The new spelling accepts ``None`` or a list of positive
  integers; direct ``samps_per_frame`` assignment keeps its legacy behavior.
