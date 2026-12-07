**Write physical multi-segment reads with differing calibrations**
  ``write_record`` and ``RecordData.write`` now derive a complete calibration
  when a flattened physical read retains a baseline but has no single gain
  across its source segments. An explicit ``formats=`` choice is now respected
  when deriving that calibration.
