**Keep gaps for samples without any channels**
  In ``split_segments``, each all-false row of ``channels_present`` between
  retained samples now leaves at least one missing frame, even when the
  timestamps are affected by jitter or clock drift.
