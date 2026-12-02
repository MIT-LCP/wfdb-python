**Expose missing digital samples in read_signals**
  ``read_signals(kind="digital")`` now returns NumPy masked arrays, including
  when no samples are missing. Masks are built from each source segment, so
  flattened reads preserve gaps across formats. ``SignalRead.write`` preserves
  masked gaps, validates target formats and sample values before creating files,
  and requires ``formats=`` when a channel's source format is ambiguous.
  ``to_physical`` uses the mask to identify gaps, so an unmasked value equal to
  a digital missing marker remains a numeric physical value.
