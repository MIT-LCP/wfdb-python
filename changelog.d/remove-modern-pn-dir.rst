**Require complete paths in newer readers**
  ``read_header``, ``read_multi_segment_headers``, ``read_record``,
  ``read_signals``, and ``read_annotations`` no longer accept ``pn_dir``.
  Pass a ``physionet://`` URI or complete HTTP URL instead. This changes
  recently released API signatures; legacy readers retain ``pn_dir`` and
  its migration warning.
