**Add readable processing argument names**
  Processing functions and QRS detectors that take ``sig`` now also accept
  ``signal``. ``compute_hr`` accepts ``qrs_indices`` alongside ``qrs_inds``,
  and ``XQRS.qrs_indices`` aliases its detected indices. Existing positional
  calls and keywords keep working without warnings.
