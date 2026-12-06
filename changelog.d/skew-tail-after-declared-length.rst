**Read stored samples past a skewed record's declared length**
  Aligned reads now use complete frames that exist after the header's
  declared length, up to the skew needed by the selected signals. Only
  samples absent from the signal file are marked missing.
