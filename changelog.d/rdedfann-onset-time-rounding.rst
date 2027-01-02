**Fix millisecond rollover in ``rdedfann`` onset times**
  ``rdedfann`` now rounds annotation onsets to whole milliseconds before
  splitting into hours, minutes, and seconds, so values like ``59.9999`` s
  format as ``00:01:00.000`` instead of ``00:00:60.000``, and negative values
  that round to zero omit the leading minus sign.
