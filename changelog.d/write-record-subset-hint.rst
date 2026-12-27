**Suggest read_record for a channel subset in write_record errors**
  When ``write_record`` rejects a ``Record`` whose channel fields disagree,
  or whose skew no longer matches its source channels, the error now
  suggests ``read_record(..., channels=[...])`` instead of ``rdrecord``.
