**Avoid copying loaded values when writing SignalRead**
  ``SignalRead.write()`` now prepares the selected record without copying its
  loaded signal arrays. Encoding still creates converted values when needed;
  the read result and its arrays remain unchanged.
