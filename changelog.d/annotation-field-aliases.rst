**Add readable annotation field aliases**
  ``Annotation`` now exposes ``sample_indices``, ``symbols``, ``subtypes``,
  ``channels``, ``numbers``, ``notes``, ``label_codes``, ``descriptions``, and
  ``n_annotations`` alongside the existing field names. The constructor
  accepts the new per-annotation names. Each value alias shares its stored
  value with the existing name; ``n_annotations`` is a read-only count of
  sample positions. Assignments through new names validate the field; direct
  assignments through existing names keep their behavior.
