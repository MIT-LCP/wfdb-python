**Split timestamped samples into segments**
  New ``split_segments`` finds where the segments of a multi-segment record
  start and end. It starts a new segment at a gap in the samples, at
  caller-supplied ``breaks``, at ``max_duration``, or when the channels that
  are present change, and can keep gaps up to ``max_gap`` in a segment as
  missing samples. Gaps are found from each sample's sequence number if given,
  which is more reliable, or otherwise from its timestamp. Each
  ``TimedSegment`` reports why it starts in ``reason`` (including ``"break"``
  for caller-supplied breaks) and, after a gap, the gap size in ``gap_frames``
  and ``gap_seconds``. ``split_segments`` and ``TimedSegment`` are
  provisional, and may change in a minor release.
