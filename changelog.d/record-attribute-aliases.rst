**Add readable signal names and count on records**
  ``Record`` and ``MultiRecord`` now expose mutable ``signal_names`` and
  ``n_signals`` aliases for ``sig_name`` and ``n_sig``. Their constructors also
  accept the new keyword names. Both spellings use the same underlying values,
  and the existing names continue to work without warnings.
