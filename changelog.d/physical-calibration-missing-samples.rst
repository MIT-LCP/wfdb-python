**Fix automatic calibration of physical signals**
  ``wrsamp`` and ``write_record`` now ignore missing samples when estimating
  signal resolution and calculate gain and baseline for expanded physical
  signals. Records containing either case can be written without supplying
  calibration values explicitly.
