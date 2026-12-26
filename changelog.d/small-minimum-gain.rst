**Keep the minimum of a signal that is close to zero**
  When writing physical values whose minimum was nonzero and within one digital
  step of 0, such as -0.0002 to 1.0 in format 212, the computed gain could turn
  the minimum into a missing sample, or raise ``IndexError`` because a sample
  was outside the range of the format.
