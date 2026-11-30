**Add in-memory annotation merging**
  ``merge_annotations`` combines two ``Annotation`` objects without parsing
  paths or writing a file. It supports an optional sample range and returns
  a new ``Annotation`` that can be saved with ``write``.
