**Make SignalRead.write slightly faster**
  ``SignalRead.write()`` no longer copies the loaded signal arrays before
  writing. Encoding still creates converted values when needed; the read
  result and written output remain unchanged.
