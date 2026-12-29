**Accept time differences as sample times in split_segments**
  ``split_segments`` now converts ``timedelta64`` times of any unit, and lists
  of ``datetime.timedelta``, to seconds, and gives segment start times as
  ``datetime.timedelta``. It used to read the stored counts of a
  ``timedelta64`` as seconds, so times in milliseconds were a thousand times
  too far apart.
