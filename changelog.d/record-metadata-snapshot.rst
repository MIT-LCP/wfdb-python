**Add a logical metadata snapshot for Record**
  ``Record.metadata`` returns an immutable view of the current frames,
  channels, calibration, and loaded signal mode. It reflects edits to legacy
  attributes without creating a second mutable copy of their values.
