**Average the beats of a record**
  New ``wfdb.processing.average_beats`` averages each channel of a
  ``RecordData`` over windows around the beats, or around the annotations with
  the given labels. Unlike ``sigavg``, it works on records and annotations that
  are already in memory, returns an ``AverageBeat`` for each channel, and
  leaves out missing samples and those outside the record.
