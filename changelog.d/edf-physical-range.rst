**Write the physical range within its EDF header fields**
  ``wfdb_to_edf`` cut the physical minimum and maximum off after 8 characters,
  which could remove the exponent of a very large or very small value.
  ``read_edf`` then raised an error or read the signal with the wrong scale,
  for example for signals in volts with a gain of 1e9. The values are now
  rounded to fit.
