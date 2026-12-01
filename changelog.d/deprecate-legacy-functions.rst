**Deprecate the legacy function names**
  ``rdrecord``, ``rdsamp``, ``rdheader``, ``rdann``, ``wrsamp``, ``wrann``,
  ``Record.wrsamp``, ``Annotation.wrann``, ``dl_database``, ``get_record_list``,
  ``get_dbs``, ``show_ann_labels``, ``show_ann_classes`` and
  ``processing.Comparitor`` now emit a ``DeprecationWarning`` that names the
  newer function to use. They keep working and will be removed in a future
  major release. Calls made by WFDB-Python itself do not warn. ``mrgann``,
  ``dl_files``, ``MultiRecord.wrsamp``, and the legacy attribute and argument
  names do not warn yet. See the migration guide.
