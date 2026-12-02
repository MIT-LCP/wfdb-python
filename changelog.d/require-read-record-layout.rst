**Require a layout in read_record**
  ``read_record`` now requires ``layout="uniform"`` or ``layout="expanded"``,
  matching ``read_signals``. Uniform layout averages multiple samples within
  a frame. This changes behavior available since 5.14.0; ``rdrecord`` keeps
  its default.
