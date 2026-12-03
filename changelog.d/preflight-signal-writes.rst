**Reject unencodable signal values before creating output files**
  ``write_record``, ``SignalRead.write``, and ``write_signals`` now check
  calibrated physical samples and digital format ranges before writing a
  header or data file. Invalid values raise ``ValueError`` without leaving a
  partial record; ``write_record`` previously raised ``IndexError`` after
  creating a header. Digital ``Record`` values equal to a format's reserved
  missing marker remain writable as missing samples.
