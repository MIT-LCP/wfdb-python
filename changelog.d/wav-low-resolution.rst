**Write readable .wav files for 8-bit records**
  ``wfdb_to_wav`` now declares 16 bits per sample for records with an ADC
  resolution of 8 bits or fewer, such as ``sample-data/3000003_0003``. It
  declared the ADC resolution but wrote 16-bit samples, so other programs read
  one byte per sample, and ``read_wav`` rejected the file.
