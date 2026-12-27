**Report the minimum signal length for XQRS filtering**
  When a selected range is too short to filter, ``XQRS.detect`` and
  ``xqrs_detect`` now report how many samples the filters need and how
  many were selected. The error remains a ``ValueError``.
