**Reject NumPy time differences as sample times**
  ``split_segments`` now raises ``ValueError`` for ``timedelta64`` input, including
  ``timedelta64[s]``. Previously it treated the stored counts as seconds regardless
  of the unit. Pass numeric times in seconds or datetime values instead.
