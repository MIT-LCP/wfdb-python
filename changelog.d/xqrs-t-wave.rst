**Fix T-wave inspection in XQRS**
  With ``t_inspect_period`` enabled, ``XQRS`` now compares the maximum absolute
  slopes of both peaks on the same scale. Changing the signal gain or polarity
  could previously change the result of this comparison. Windows shorter than
  two samples now skip the comparison instead of raising an error.
