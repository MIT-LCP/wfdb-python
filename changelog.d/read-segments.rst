**Read multi-segment records without combining them**
  New ``read_segments`` returns a ``SegmentedRecordData`` with the master and
  channel-defining headers plus ordered, clipped segment entries. Real
  segments contain ``RecordData`` values with only their present selected
  channels; ``~`` gaps have ``data=None``. The selected segments are loaded
  eagerly, and data segments with selected channels can be written on their
  own.
