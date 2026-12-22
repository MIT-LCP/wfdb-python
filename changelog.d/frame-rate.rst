**Choose a frame rate for signals with different sampling frequencies**
  New ``frame_rate`` returns the highest frame rate that every given sampling
  frequency is a whole multiple of, including frequencies that are not whole
  numbers. It warns when the frame rate is so low that one of the frequencies
  was probably rounded, or raises with ``strict=True``.
