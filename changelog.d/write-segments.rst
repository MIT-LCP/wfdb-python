**Write selected multi-segment records**
  New ``write_segments`` and ``SegmentedRecordData.write`` write fixed- and
  variable-layout records from loaded segments without a legacy
  ``MultiRecord``. They preserve boundaries and ``~`` gaps, generate distinct
  destination segment names, and stage files before replacing local output.
  A real segment with no selected channels becomes a ``~`` gap of the same
  length, so its original name and header are not included in the new record.
  Segment and layout headers take their start times, including dates, from
  the selected master. ``formats`` chooses a writable storage format for
  every channel, or one per selected channel in master order. A fixed-layout
  selection containing only gaps is rejected, because no data segment would
  define its channels.
