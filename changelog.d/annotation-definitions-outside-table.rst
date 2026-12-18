**Apply custom type definitions outside a definitions table**
  ``read_annotations`` and ``rdann`` now apply a custom type definition at the
  start of an annotation file even when it is not inside a
  ``## annotation type definitions`` table, as WFDB C does and the WFDB
  specification requires. For example, the type 42 annotations of
  ``sample-data/12726.wabp`` now have the symbol ``CAL``. ``custom_labels`` is
  now always a DataFrame, including when only ``label_store`` is returned.
