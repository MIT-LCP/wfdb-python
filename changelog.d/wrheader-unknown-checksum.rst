**Fix wrheader for an unknown checksum**
  ``Record.wrheader`` no longer raises ``TypeError`` when a signal has no
  checksum but has a later field, such as a description, as a record read from
  a JSON header can. If the record holds its digital samples, the checksum is
  computed from them. Otherwise a classic header gets a checksum of 0, and a
  JSON header leaves it out.
