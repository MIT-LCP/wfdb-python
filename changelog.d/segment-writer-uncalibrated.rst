**Handle uncalibrated signals in SegmentedRecordWriter**
  ``SegmentedRecordWriter`` no longer writes ``None`` into classic layout
  headers or raises ``TypeError`` or ``HeaderSyntaxError`` when segments
  contain uncalibrated signals (``adc_gain=None``). A signal that is
  uncalibrated in every segment stays uncalibrated in the layout header.
  When calibrated and uncalibrated segments are mixed, or when
  ``layout_calibration`` is given, uncalibrated segments use the WFDB
  default gain of 200.
