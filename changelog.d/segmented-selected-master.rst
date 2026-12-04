**Describe and edit the selected master view of segmented reads**
  ``SegmentedRecordData.metadata`` now describes the selected master frames,
  channels, start time, and loaded signal kind and layout separately from
  ``source_header``. ``with_segment`` validates a replacement data segment,
  and ``shift_time`` moves the selected master and stated segment times
  together without changing source provenance. Segmented reads pickled by
  5.18.0 or 6.0.0 remain usable after loading.
