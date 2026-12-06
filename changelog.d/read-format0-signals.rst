**Read missing format 0 signals**
  ``read_record`` and ``read_segments`` now return fully masked digital
  values or ``NaN`` physical values for format 0 signals. Legacy physical
  reads also return ``NaN``; legacy digital reads raise a clear ``ValueError``
  pointing to ``read_record(..., kind="digital")``. Other signals in the
  record remain readable.
