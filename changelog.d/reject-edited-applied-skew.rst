**Reject new skew on already aligned signal values**
  Writing a record whose source skew was applied during reading now rejects
  newly assigned nonzero skew before creating files. Clearing or retaining
  the source skew still writes aligned values without skew in the header,
  including after manually removing channels with no remaining skew.
