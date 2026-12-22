**Write multi-segment records from new data**
  New ``SegmentedRecordWriter`` writes a multi-segment record from segments
  added one at a time, with their start times. It fills the gaps between
  segments with ``~`` segments, writes each segment as it is added, and writes
  the layout and master headers when it is closed. Each signal of the layout
  segment gets the largest gain it has in any segment.

**Write every field before the names in layout headers**
  ``write_segments`` wrote the signal names of a layout header directly after
  the units. WFDB C reads a name only after the ADC resolution, ADC zero,
  initial value, checksum and block size, which are now written as 0.
