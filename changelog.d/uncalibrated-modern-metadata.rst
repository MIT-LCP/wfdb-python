**Report uncalibrated gains and default ADC resolution in modern metadata**
  ``read_header``, ``RecordData.metadata``, and
  ``SegmentedRecordData.metadata`` now report ``adc_gain=None`` for an
  omitted or zero gain, and the WFDB specification's default ADC resolution
  for an omitted or zero value. Physical conversion still uses gain 200.
  Writing an uncalibrated ``RecordData`` keeps the signal uncalibrated.
  Legacy record fields are unchanged.
