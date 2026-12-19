**Read exponents in header numbers**
  Header readers now accept both ``e`` and ``E`` in sampling frequencies,
  counter frequencies, base counter values and ADC gains. For example, a
  sampling frequency of ``3.6e2`` is now read as 360 Hz. A
  sampling frequency that is not greater than zero is now an error, and a
  counter frequency that is not greater than zero is treated as not given,
  as in WFDB C.
