**Add a readable signal count alias on records**
  ``Record`` and ``MultiRecord`` now expose ``n_signals`` as a mutable alias
  for the declared ``n_sig`` count. Their constructors accept either spelling.
  The alias does not infer a count from loaded arrays or change the behavior
  of existing reads and writes.
