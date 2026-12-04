**Read gaps in format 8 signals**
  ``read_signals`` now represents gaps in format 8 multi-segment records with
  masked digital samples or physical NaNs. Conversions preserve those gaps.
  Physical-to-digital conversion also works for format 8 reads without gaps.
  The legacy ``Record.adc()`` method now also works for format 8 records
  without gaps.
  Legacy ADC conversion now raises a clear ``ValueError`` for a format 8 NaN.
  A masked format 8 digital read cannot be projected to a legacy ``Record``
  because format 8 has no missing-sample marker. Writing such a read requires
  a writable target format with a marker, such as ``formats="16"``.
