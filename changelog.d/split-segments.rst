**Split timestamped samples into segments**
  New ``split_segments`` finds where the segments of a multi-segment record
  start and end, from the time of each sample. It fills gaps up to
  ``max_gap`` with missing samples, and starts a new segment at a longer gap,
  at ``max_duration``, or when the channels that are present change. Frames
  are counted from the interval between samples, so clock drift does not
  build up within a segment.
