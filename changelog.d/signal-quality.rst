**Summarize per-channel signal quality**
  New ``wfdb.processing.signal_quality`` summarizes missing, flat, clipped, and
  out-of-range sample fractions, valid-sample statistics, and optional problem
  intervals for ``RecordData``, ``SegmentedRecordData``, ``Record``, and
  ``MultiRecord`` inputs, returning ``SignalQuality`` and ``QualityInterval``
  results.
