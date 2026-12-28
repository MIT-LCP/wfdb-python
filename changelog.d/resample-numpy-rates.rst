**Keep resampled signals at the expected length**
  When a sampling frequency is a NumPy scalar such as ``int16`` or
  ``float32``, ``resample_sig`` could return the wrong number of samples.
  This also affected annotation positions in ``resample_singlechan`` and
  ``resample_multichan``.
