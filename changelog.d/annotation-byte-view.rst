**Reduce memory use when reading annotations**
  ``read_annotations`` now decodes byte pairs directly from the input array.
  This saves memory especially when reading only the beginning of a long
  annotation file with ``stop``.
