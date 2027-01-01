**Use less memory when splitting long recordings**
  ``split_segments`` now compares successive samples in blocks, avoiding
  several full-length arrays of time differences and gap sizes.
