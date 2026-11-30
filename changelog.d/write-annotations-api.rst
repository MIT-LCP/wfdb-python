**Add a readable annotation writer**
  ``write_annotations(path, annotation)`` writes a mutable ``Annotation`` to
  an explicit local or cloud filename without changing the source object.
  Annotation writing now accepts digit-prefixed annotators such as ``16a``.
  The legacy ``wrann`` interfaces remain available.
