**Keep missing samples on the resampled signal's grid**
  ``resample_sig``, ``resample_singlechan`` and ``resample_multichan`` no longer
  lose gaps between output samples or at the end of a recording when
  downsampling. A missing sample halfway between two outputs goes to the
  later one, as for annotations. Rounding errors in output times no longer
  mark a valid input sample next to a gap as missing.
