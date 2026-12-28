**Write segmented records with write_record**
  ``write_record`` accepts the ``SegmentedRecordData`` that ``read_segments``
  returns, and writes it as a multi-segment record. ``write_record``,
  ``write_segments`` and ``SegmentedRecordData.write`` can write the record's
  annotations with it, including into a ``.wfdb`` archive. A legacy
  ``MultiRecord`` is still not accepted; the error suggests ``read_segments``.
