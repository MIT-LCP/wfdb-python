**Keep comment annotations at time 0**
  ``read_annotations`` and ``rdann`` no longer drop comment annotations at
  time 0 that are not definitions. Following the WFDB specification, only
  the leading comments at time 0 with a subtype of 0 whose note starts with
  ``#`` or a type number are read as definitions; the first annotation that
  is not one ends them. For example, ``sample-data/03700181.gqrsh`` now
  returns the comment that records the gqrs command line, as ``rdann`` in
  the WFDB Software Package does.
