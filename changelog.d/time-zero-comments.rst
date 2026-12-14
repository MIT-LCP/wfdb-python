**Keep comment annotations at time 0**
  ``read_annotations`` and ``rdann`` no longer drop comment annotations at
  time 0 that are not definitions. Following the WFDB specification, only
  the leading comments at time 0 with a subtype of 0 whose note starts with
  ``#`` or a type number are read as definitions; the first annotation that
  is not one ends them. For example, the comment that records the gqrs
  command line in ``sample-data/03700181.gqrsh`` and ``sample-data/100.qrs``
  is now returned. WFDB C also returns it in the first file. In the second
  it drops it, because it treats any comment at the start of a file as a
  definition (see the specification's differences from WFDB C).
