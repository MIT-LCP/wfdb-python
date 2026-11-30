**Add a readable annotation writer**
  ``write_annotations(path, annotation)`` writes a mutable ``Annotation`` to
  an explicit local or cloud filename without changing the source object.
  Annotation writing now accepts digit-prefixed annotators such as ``16a``.
  Reads retain raw label codes when a symbol or description is unknown, so
  annotations with those codes can be written without losing them. Edits to
  known symbols and descriptions are still written when other labels have no
  known name.
  The legacy ``wrann`` interfaces remain available.
