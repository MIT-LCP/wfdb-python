**Read odd-length WAV data chunks**
  ``read_wav`` now accepts the RIFF padding byte at the end of an odd-length
  data chunk and returns only the declared samples.
