**Learn from the selected range in XQRS**
  ``XQRS.detect`` and ``xqrs_detect`` with ``start`` and ``stop`` now give
  the same beats as detection on that part of the signal alone. Learning
  compared the peaks in the range with the length of the whole signal, and
  skipped the last peak it could use. The check for a flat signal also now
  looks only at the selected range.
