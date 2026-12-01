**Inspect preserved multi-segment records without interpreting empty entries**
  ``MultiRecord.segment_views`` now gives each segment's kind, name, index,
  and frame range in the returned view. It distinguishes layout headers, gaps,
  and data segments even when ``MultiRecord.segments`` contains ``None``.
  Combined records' ``source_segments`` also expose ``kind`` and ``n_frames``.
