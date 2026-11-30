**Clarify source location arguments**
  Document how record and annotation readers use local paths, cloud and
  PhysioNet URIs, and local archives. ``pn_dir`` remains supported for
  custom index servers while new PhysioNet calls can use an explicit URI.
  Combining a URI with ``pn_dir`` now raises a clear ``ValueError``.
