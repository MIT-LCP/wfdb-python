**Write the start date and time in wfdb_to_edf**
  ``wfdb_to_edf`` now writes the record's start date and time to the EDF
  header. It always wrote ``01.01.85`` and ``00.00.00`` and ``Startdate not
  recorded``. A start time without a date is now kept as well, and the EDF+
  warning about a missing start date is only printed when the date is missing.
  A year outside 1985 to 2084 is written as ``yy`` in the date field, as EDF+
  requires, and ``read_edf`` then takes the year from the ``Startdate``.
  ``read_edf`` now reads a two-digit year with the EDF rule (``85`` to ``99``
  as 1985 to 1999 and ``00`` to ``84`` as 2000 to 2084) instead of a cut-off
  at 1970.
