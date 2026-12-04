**Write accurate initial values and checksums from RecordData**
  ``RecordData.write`` and ``write_record(path, RecordData)`` now derive
  ``init_value`` and ``checksum`` from the encoded samples on every write.
  This corrects stale source declarations after frame smoothing or skew
  alignment. Some header bytes change: checksums may use an equivalent
  unsigned form, and headers that omitted ADC fields may gain ``adc_res`` and
  ``adc_zero`` when the derived declarations require them. Signal data bytes
  are unchanged. The mutable ``Record`` writer keeps its existing behavior.
