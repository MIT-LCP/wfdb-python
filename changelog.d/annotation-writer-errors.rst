**Clear errors for invalid annotation writer inputs**
  ``write_annotations``, ``Annotation.write``, and ``wrann`` now report
  invalid inputs with plain messages. A non-empty annotation without a label
  field raises ``ValueError`` instead of a bare ``Exception``, and a field of
  the wrong type raises ``TypeError`` naming what the field should be. A
  ``sample``, ``label_store``, ``subtype``, ``chan``, or ``num`` array that is
  not one-dimensional or has a non-numeric type is now rejected with a clear
  ``TypeError`` instead of failing inside NumPy.
