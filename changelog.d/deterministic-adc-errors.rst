**Report invalid ADC fields in a stable order**
  Signal header fields are validated in specification order, so a record with
  several invalid ADC fields reports the same first error on every run.
