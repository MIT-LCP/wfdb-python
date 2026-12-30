**Reduce memory use when writing annotations**
  ``write_annotations`` now packs annotation fields into a single byte
  buffer. This reduces peak memory use when writing long recordings.
