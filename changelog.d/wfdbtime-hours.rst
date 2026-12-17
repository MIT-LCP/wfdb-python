**Fix wfdbtime for times of an hour or more**
  ``wfdbtime`` now splits times of an hour or more into hours, minutes and
  seconds. Previously, sample numbers and seconds of an hour or more raised an
  exception, ``'e'`` gave the wrong sample number and times for records of an
  hour or more, and absolute times gave the wrong elapsed time and stopped the
  arguments after them from being converted.
