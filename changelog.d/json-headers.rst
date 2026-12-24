**Read and write JSON header files**
  Header files in the JSON encoding of the WFDB specification are read wherever
  classic header files are, including segments of multi-segment records and
  headers inside ``.wfdb`` archives. The writers have a ``header_encoding``
  argument to write them; classic headers remain the default.
