**Round standalone annotation indices to the nearest sample**
  ``resample_ann`` now rounds to the nearest sample at the target frequency,
  with ties going to the later sample. Annotations previously rounded down
  can move one sample later. Pass ``output_length=len(y)`` to cap these
  indices at the last sample of a resampled signal ``y``.
