**Keep half-frame intervals in split_segments**
  ``split_segments`` no longer depends on the magnitude of the times at
  half-frame boundaries: an interval of exactly half a frame, such as
  [2.001, 2.002] at 500 Hz, is not an error, and an interval of exactly
  one and a half frames does not leave a false gap.
