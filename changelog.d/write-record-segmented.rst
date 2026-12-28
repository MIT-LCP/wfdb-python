**Write segmented records with write_record**
  ``write_record`` now accepts ``SegmentedRecordData`` from ``read_segments``,
  sharing the underlying writer with ``write_segments`` and supporting
  ``annotations`` for directories, cloud storage, and ``.wfdb`` archives.
