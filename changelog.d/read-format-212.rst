**Use less memory when reading format 212**
  WFDB now unpacks the 12-bit samples directly into the output array,
  including the last sample of a record with an odd number of samples.
