**Report a signal file that ends before the frames its header declares**
  Reading a signal file that is shorter than its header now raises a
  ``ValueError`` naming the file, its size in bytes, and the size the header
  needs for the number of frames it declares, instead of a ``cannot reshape
  array`` or ``could not broadcast`` error from NumPy.
