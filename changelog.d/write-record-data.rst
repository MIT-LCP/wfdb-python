**Write RecordData with write_record**
  ``write_record(path, data)`` now accepts ``RecordData`` and produces the
  same files as ``data.write(path)``. Both forms accept ``signal_alignment``
  and ``formats`` for this type. ``kind`` and ``layout`` continue to select
  loaded forms only for mutable ``Record`` objects. Existing ``Record``
  writing behavior is unchanged.
