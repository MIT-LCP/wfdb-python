**Detect beats with xqrs_detect when samples are missing**
  ``xqrs_detect`` and ``XQRS`` returned no beats at all if one sample of the
  signal was missing (NaN), because the bandpass filter spread it to every
  sample. They now interpolate over missing samples before filtering, and don't
  look for beats in a gap.
