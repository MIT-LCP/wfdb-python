**Keep annotations on exact sample boundaries when resampling**
  ``resample_ann`` now scales the sample indices before dividing by the input
  rate so that, for example, sample 700 at 700 Hz maps to 360 at 360 Hz.
  When downsampling truncates the last interval, ``resample_singlechan`` and
  ``resample_multichan`` keep its annotations on the final output sample.
  They raise ``ValueError`` for annotations outside the input signal.
  ``resample_sig`` raises ``ValueError`` if resampling would yield no samples.
