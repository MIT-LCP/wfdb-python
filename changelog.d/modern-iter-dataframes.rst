**Use modern arguments for iter_dataframes**
  ``iter_dataframes`` now uses ``path``, ``start``, ``stop``, ``kind``,
  ``signal_alignment``, and ``resolution``. Use a complete ``physionet://``
  URI instead of ``pn_dir``. DataFrames remain uniform, averaging channels
  with multiple samples per frame. Channel-name selection uses the same
  missing-name policy as ``read_record``.
