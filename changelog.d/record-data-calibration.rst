**Edit digital calibration with an explicit meaning**
  ``RecordData.with_calibration(adc_gain=..., baseline=..., mode=...)`` now
  validates a complete per-channel calibration. ``mode="reinterpret"`` keeps
  the digital samples; ``mode="rescale"`` adjusts them using the existing ADC
  rounding rule to preserve physical values as closely as possible. Rescaling
  rejects unknown current calibration and values outside the target format's
  valid range. Physical values continue to choose calibration when written.
