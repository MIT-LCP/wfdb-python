**Leave Record feature counts unchanged when an empty signal fails**
  ``Record.set_d_features`` no longer changes ``sig_len`` or ``n_sig`` before
  raising on an empty digital signal.
