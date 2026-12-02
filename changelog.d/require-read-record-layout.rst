Changed
-------
- Require an explicit ``layout="uniform"`` or ``layout="expanded"`` on
  ``read_record``, matching ``read_signals``. Uniform layout averages multiple
  samples within a frame, so callers must now choose that behavior.
