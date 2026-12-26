**Convert records without ADC fields to EDF and WAV**
  ``wfdb_to_edf`` and ``wfdb_to_wav`` raised a ``TypeError`` for records whose
  header omits the ADC resolution or ADC zero, and ``wfdb_to_edf`` also did so
  for signals without a description. They now take an unknown resolution from
  the signal format, up to 16 bits. ``wfdb_to_edf`` also limits a resolution
  given in the header to 16 bits. ``wfdb_to_wav`` no longer writes silence
  when the ADC resolution is 0 or above 16 bits, and raises a ``ValueError``
  for samples that do not fit in 16 bits instead of wrapping them. The header
  written with ``write_header=True`` now has the checksum of the samples in the
  .wav file.
