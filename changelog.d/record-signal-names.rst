**Add a readable signal names alias on records**
  ``Record`` and ``MultiRecord`` now expose a mutable ``signal_names`` alias
  for ``sig_name``. Their constructors also accept the new keyword. Both
  spellings use the same underlying list, and the existing name continues
  to work without warnings.
