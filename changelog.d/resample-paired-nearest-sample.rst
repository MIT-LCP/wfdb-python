**Place annotations on the nearest output sample when resampling**
  ``resample_singlechan`` and ``resample_multichan`` now put each annotation on
  the nearest output sample, rounding half up, so an annotation and its event in
  the resampled signal no longer end up one sample apart. Positions now follow
  the signal's actual output spacing rather than the rate ratio, so annotations
  can move by one sample in either direction. On record 100 at 360 to 250 Hz,
  compared with the previous release, 304 annotations move one sample later,
  208 move one sample earlier, and 1,762 do not move.
