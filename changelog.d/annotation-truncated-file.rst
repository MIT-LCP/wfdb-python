**Report a truncated annotation file with the file and the byte offset**
  ``read_annotations`` on a damaged annotation file now raises a ``ValueError``
  naming the file and the byte where reading stopped, instead of an
  ``IndexError`` when the file is cut inside an annotation or a
  ``cannot reshape array`` error when the byte count is odd. The offset is
  where the incomplete annotation starts. Truncated SKIP words, AUX notes,
  custom type definitions and annotation fields are all covered.
