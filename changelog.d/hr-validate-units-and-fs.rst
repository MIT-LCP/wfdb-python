**Validate units and sampling frequency in calc_rr and calc_mean_hr**
  ``calc_rr`` and ``calc_mean_hr`` now raise ``ValueError`` for an unrecognized
  ``qrs_units`` or ``rr_units``, and for a missing, non-positive, or non-finite
  ``fs`` when a unit conversion needs it, instead of silently returning
  incorrect results. The checks run before the early returns for empty input.
