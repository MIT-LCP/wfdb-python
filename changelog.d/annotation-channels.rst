**Add a readable annotation channel alias**
  ``Annotation`` now exposes ``channels`` as a mutable alias for ``chan`` and
  accepts it as a constructor keyword. The two names share one array. The
  new name accepts a one-dimensional NumPy array of channel numbers from 0
  through 255, or ``None``; direct ``chan`` assignment keeps its behavior.
