**Validate units, lengths and sampling frequencies in heart rate functions**
  ``calc_rr`` and ``calc_mean_hr`` now raise ``ValueError`` for an unrecognized
  ``qrs_units`` or ``rr_units``, and for a missing, non-positive, or non-finite
  ``fs`` when a unit conversion needs it, instead of silently returning
  incorrect results. The checks run before the early returns for empty input.
  ``compute_hr`` now raises ``ValueError`` for an ``n_samples`` that is not a
  non-negative integer, and for an ``fs`` that is not a positive finite number.
