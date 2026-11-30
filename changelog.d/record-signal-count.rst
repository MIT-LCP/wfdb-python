**Add a readable signal count alias on records**
  ``Record`` and ``MultiRecord`` now expose ``n_signals`` as a mutable alias
  for the declared ``n_sig`` count. Their constructors accept either spelling.
  The new spelling requires a non-negative integer or ``None``; the existing
  ``n_sig`` assignment remains unchanged. ``MultiRecord.wrsamp`` now rejects
  a master channel count that disagrees with its fixed-layout segments or
  variable-layout header before writing files.
