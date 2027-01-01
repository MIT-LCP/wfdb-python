**Use less memory when resampling signals with gaps**
  When the output spacing is less than two input samples, ``resample_sig``
  now maps the boundaries of missing runs to the output grid. This also
  reduces memory use in ``resample_singlechan`` and ``resample_multichan``.
