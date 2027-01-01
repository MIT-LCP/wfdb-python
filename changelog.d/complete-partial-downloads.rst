**Complete partly downloaded files from other servers**
  After ``set_db_index_url``, ``dl_files``, ``dl_database`` and
  ``download_records`` no longer corrupt a partly downloaded file by appending
  the whole file to it, when the server doesn't support range requests, or by
  appending the rest more than once, when the file holds several signals. Each
  file is now downloaded once, instead of once for each of its signals.
