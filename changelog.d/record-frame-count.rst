**Add a readable frame count alias on records**
  ``Record`` and ``MultiRecord`` now expose ``n_frames`` as a mutable alias for
  ``sig_len``. It counts base sample frames, including when expanded channels
  contain more samples. Their constructors accept either spelling. Assignment
  through the new name requires a non-negative integer or ``None``; direct
  ``sig_len`` assignment keeps its legacy behavior.
  ``write_record`` and ``Record.write`` now reject a declared frame count
  that disagrees with the selected signal values before writing files.
