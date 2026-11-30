**Add record-specific download names**
  ``download_records`` and ``list_records`` make the WFDB-specific scope of
  these operations explicit. ``download_records`` includes annotations only
  when requested and returns the selected file paths. ``list_records`` expands
  nested ``RECORDS`` folders.
  The existing ``dl_database`` and ``get_record_list`` names continue to work.
