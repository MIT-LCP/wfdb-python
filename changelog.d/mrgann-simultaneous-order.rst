**Keep the order of simultaneous annotations in mrgann**
  ``mrgann`` could shuffle annotations that share a sample. They now keep their
  original order, with those from the first file before those from the second,
  as in ``merge_annotations``.
