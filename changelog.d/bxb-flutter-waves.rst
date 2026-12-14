**Match bxb for flutter waves and non-integer sampling frequencies**
  ``bxb`` and ``bxb_record`` now pair ventricular flutter waves (``!``, FLWAV)
  like beats, as the WFDB bxb program does: a flutter wave matched with a beat
  is counted in row O or column o, and it takes part in RR intervals. They
  also convert seconds to samples as bxb does, rounding to whole samples, so
  the RMS RR interval error and total shutdown time agree with bxb when the
  sampling frequency is not an integer.
