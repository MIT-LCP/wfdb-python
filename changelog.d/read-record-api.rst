**Add a readable record reader**
  ``read_record`` returns the same mutable ``Record`` or ``MultiRecord`` as
  ``rdrecord``, with explicit ``path``, ``start``, ``stop``, ``kind``,
  ``layout``, ``combine_segments``, and ``resolution`` arguments. The legacy
  ``rdrecord`` API remains unchanged. Invalid ranges reported by the new
  readers now use ``start`` and ``stop`` in their error messages.
