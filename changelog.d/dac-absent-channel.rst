**Convert digital records with absent channels to physical values**
  ``Record.dac`` raised ``KeyError: None`` for a multi-segment record read with
  ``physical=False`` when a channel was in none of the segments of the window.
  That channel is now ``NaN``.
