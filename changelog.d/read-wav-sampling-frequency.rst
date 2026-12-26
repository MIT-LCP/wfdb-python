**Return one sampling frequency from read_wav**
  ``read_wav`` now sets ``fs`` of the returned record to a number. It was a list
  with one entry per channel, so ``to_dataframe`` and ``plot_wfdb``
  failed for the record.
