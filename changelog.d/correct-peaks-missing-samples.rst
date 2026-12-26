**Correct peaks in signals with missing samples**
  With ``peak_dir="compare"``, which is the default, one missing sample (NaN)
  close to a peak could make ``correct_peaks`` move every peak of the signal in
  the wrong direction. With any ``peak_dir``, it could move peaks close to a
  missing sample onto that sample. ``correct_peaks`` and ``shift_peaks`` now
  skip missing samples, and keep a peak where it is if there are only missing
  samples within ``search_radius``.
