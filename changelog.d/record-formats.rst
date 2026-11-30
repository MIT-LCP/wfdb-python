**Add a readable record format alias**
  ``Record`` now exposes ``formats`` as a mutable alias for the per-channel
  ``fmt`` list and accepts it as a constructor keyword. Both names share the
  same list, including after reads, copies, and writes. The new spelling
  accepts known WFDB format codes; direct ``fmt`` assignment keeps its
  existing behavior.
