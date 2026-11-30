**Add a readable annotation reader**
  ``read_annotations`` accepts an annotation filename or a record stem or
  archive with an ``annotator`` argument. It uses ``start``, ``stop``,
  ``relative_samples``, and ``label_fields`` while returning the same mutable
  ``Annotation`` as ``rdann``. The legacy ``rdann`` API remains unchanged.
