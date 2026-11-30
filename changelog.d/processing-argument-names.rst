**Add readable processing argument names**
  Processing functions and QRS detectors that take ``sig`` now also accept
  ``signal``. ``correct_peaks`` and ``shift_peaks`` accept ``peak_indices``;
  ``compute_hr`` accepts ``qrs_indices`` and ``n_samples``; ``calc_rr`` accepts
  ``qrs_locations``; ``bxb`` accepts ``n_frames``; and ``gqrs_detect`` accepts
  ``digital_signal``. ``XQRS.signal`` and ``XQRS.qrs_indices`` alias its input
  signal and detected indices. Existing positional calls and keywords keep
  working without warnings.
