**Improve XQRS learning at high sampling rates**
  XQRS now scales its calibration wavelets with the expected QRS duration
  and retries with a broader wavelet when needed. This improves learning
  from 1000 Hz ECG signals without changing the public API.
