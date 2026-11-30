**Add a readable record writer**
  ``write_record(path, record)`` writes the current values and metadata of a
  single-segment ``Record`` to a local record stem, supported cloud URI, or
  local ``.wfdb`` archive. It leaves the input object unchanged and requires
  an explicit ``kind`` or ``layout`` when several signal forms are loaded.
  The legacy ``wrsamp`` interfaces remain available.
