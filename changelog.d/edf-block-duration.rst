**Write the exact block duration in wfdb_to_edf**
  ``wfdb_to_edf`` no longer rounds the duration of a data block down to whole
  seconds. Records with many channels or a high sampling frequency need blocks
  shorter than one second, so their duration was written as 0 and the file was
  read with the wrong sampling frequency. Frequencies that do not give a whole
  number of frames in ten seconds, such as 0.25 Hz, were also wrong.
