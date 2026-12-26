**Avoid false beats around missing samples in gqrs_detect**
  With a physical signal, ``gqrs_detect`` treated missing samples (NaN) as the
  lowest possible value, so the edges of a gap could be reported as beats. It now
  holds the last valid sample in a gap, like WFDB's ``gqrs``. Masked samples of
  a digital signal, as ``read_record(..., kind="digital")`` gives, are held in
  the same way.
