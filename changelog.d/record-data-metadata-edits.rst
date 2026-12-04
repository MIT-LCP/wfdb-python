**Edit RecordData channel labels and comments**
  ``RecordData.with_channels(names=..., units=...)`` and
  ``RecordData.with_comments(...)`` return independent results with validated
  header text. Names may contain internal spaces and are checked for
  uniqueness only when supplied, so unit corrections work on records with
  duplicate source names. The selected view changes while source provenance
  stays unchanged. Changing units corrects the label without rescaling
  samples or changing calibration.
