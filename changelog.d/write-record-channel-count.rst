**Validate channel counts before writing records**
  ``write_record`` and ``Record.write`` now reject mismatches between a stated
  ``n_sig``, the selected signal array, and supplied per-channel header fields
  before writing any files. The error names the mismatched field and counts.
  An unset ``n_sig`` is inferred from the selected array on the writer's copy.
