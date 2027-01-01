**Use annotation descriptions in beat comparisons and averages**
  ``bxb`` and ``average_beats`` now use the correct beat labels when
  annotations are read with ``label_fields="description"``. If a description
  cannot be mapped to a single label, read the numeric codes with
  ``label_fields="label_store"``.
