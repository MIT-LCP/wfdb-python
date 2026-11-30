**Report unsupported signal formats before writing**
  ``Record.wrsamp`` now raises a clear error for unsupported formats before
  converting physical values or creating output files. The error lists all
  writable formats, including 212.
