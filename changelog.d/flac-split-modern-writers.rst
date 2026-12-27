**Split FLAC signal files automatically in modern writers**
  ``write_signals``, ``write_record``, ``Record.write``, ``RecordData.write``,
  ``write_segments`` and ``SegmentedRecordWriter`` now split FLAC signal groups
  (formats 508, 516 and 524) into multiple ``.dat`` files when a group has more
  than 8 channels or channels with different ``samples_per_frame`` in expanded
  layout. Previously, these writes failed with a FLAC channel limit or sampling
  rate error.
