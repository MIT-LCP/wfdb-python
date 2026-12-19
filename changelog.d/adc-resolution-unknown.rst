**Report an ADC resolution that is not given as unknown**
  ``read_header`` and the metadata of ``read_record`` and ``read_segments``
  now report ``adc_res`` as ``None`` when a header omits the ADC resolution
  or gives it as 0, as the WFDB specification now requires. They previously
  reported the format's default, such as 12 bits. The ADC resolution
  describes the converter that digitized the signal, which the format does
  not determine. ``rdheader`` and ``rdrecord`` are unchanged.
