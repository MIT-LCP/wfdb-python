**Choose calibration when writing physical RecordData**
  ``RecordData.write`` and ``write_record`` now accept paired ``adc_gain`` and
  ``baseline`` options for physical ``RecordData``. The options are validated
  before files are created and leave the loaded data unchanged. Explicit
  calibration and format overrides regenerate sample-dependent header fields,
  including initial values and checksums.
