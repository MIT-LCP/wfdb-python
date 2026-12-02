Changed
-------
- Update ``iter_dataframes`` to use the modern read arguments ``path``,
  ``start``, ``stop``, ``kind``, ``signal_alignment``, and ``resolution``.
  Remove ``pn_dir``; use a complete ``physionet://`` URI instead. A DataFrame
  has uniform layout, so multi-frequency channels are averaged within frames.
  Channel-name selection now uses the same missing-name policy as
  ``read_record``.
