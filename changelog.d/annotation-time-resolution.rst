**Read exponents in annotation time resolutions**
  ``read_annotations`` and ``rdann`` now read the full time resolution when
  it is written in scientific notation. For example, ``3.6e2`` was read as
  3.6 Hz instead of 360 Hz. Small positive frequencies now survive a round
  trip without being rounded to zero. Writers reject non-finite frequencies.
