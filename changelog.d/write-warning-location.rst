**Point overwrite warnings to the write call**
  Warnings about replacing another record's signal file now identify the
  user's write call. Filters scoped to the ``wfdb`` module no longer suppress
  these warnings, because they are attributed to the caller's module.
