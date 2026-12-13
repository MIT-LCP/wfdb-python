**Place annotations on the nearest output sample when resampling**
  ``resample_singlechan`` and ``resample_multichan`` now put each annotation on
  the nearest output sample, rounding half up, so an annotation and its event in
  the resampled signal no longer end up one sample apart. Integer annotations of
  any width are widened before scaling. ``resample_ann`` is unchanged.
