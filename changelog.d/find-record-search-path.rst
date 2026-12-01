**Find local records in an explicit search path**
  ``find_record`` returns the first local record stem or archive found in an
  ordered list of directories. ``wfdb_search_path`` reads simple local
  directories from the ``WFDB`` environment variable when called explicitly.
  Existing readers keep using only the path they are given.
