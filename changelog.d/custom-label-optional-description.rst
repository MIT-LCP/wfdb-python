**Read and write custom annotation types without descriptions**
  ``read_annotations`` and ``rdann`` now accept custom type definitions that
  give only a numeric code and mnemonic. A missing description is ``None``
  and remains absent when the annotation is written again. Malformed
  definition lines raise a ``ValueError`` naming the line.
