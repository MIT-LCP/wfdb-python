**Edit RecordData channel labels and comments**
  ``RecordData.with_channels(names=..., units=...)`` and
  ``RecordData.with_comments(...)`` return independent results with validated
  printable ASCII header text. Comments cannot begin or end with spaces or
  ``#`` because the current reader strips them. Names may contain internal
  spaces; uniqueness is checked only when names are supplied, so unit
  corrections work on records with duplicate source names. The selected view
  changes while source provenance
  stays unchanged. Changing units corrects the label without rescaling
  samples or changing calibration.
