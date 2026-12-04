**Fill required ADC fields when writing derived signal declarations**
  Writing a selected or edited record whose source header omits ``adc_res``
  or ``adc_zero`` now fills those fields when a derived initial value or
  checksum requires them on the output signal line. This also fixes legacy
  partial writes of such records.
