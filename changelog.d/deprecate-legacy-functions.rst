**Deprecate the legacy function names**
  ``rdrecord``, ``rdsamp``, ``rdann``, ``Record.wrsamp``, ``Annotation.wrann``,
  ``dl_database``, ``get_record_list``, ``get_dbs``, ``show_ann_labels``,
  ``show_ann_classes`` and ``processing.Comparitor`` now emit a
  ``DeprecationWarning`` that names the newer function to use. They keep
  working and will be removed in a future major release. Calls made by
  WFDB-Python itself do not warn. Names whose replacement does not yet cover
  every use (``rdheader``, the module-level ``wrsamp`` and ``wrann``,
  ``mrgann``, ``dl_files`` and ``MultiRecord.wrsamp``) do not warn, and nor do
  the legacy attribute and argument names. See the migration guide.
