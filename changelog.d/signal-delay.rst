**Measure the delay between two signals**
  ``wfdb.processing.signal_delay`` takes the beats detected in two signals,
  such as an ECG and a blood pressure, and reports the delay between them in
  each window of the record. It finds delays longer than a beat, and reports
  none where the beats cannot tell two delays apart.
