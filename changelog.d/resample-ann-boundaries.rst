**Keep annotations on exact sample boundaries when resampling**
  ``resample_ann`` now scales the sample indices before dividing by the input
  rate so that, for example, sample 700 at 700 Hz maps to 360 at 360 Hz.
