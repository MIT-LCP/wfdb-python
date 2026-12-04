**Correct partial reads of format-8 signals**
  Windowed reads beginning after frame zero now include preceding stored
  differences when reconstructing format-8 samples. This fixes incorrect
  values in ``read_signals``, ``read_record``, ``rdrecord``, and multi-segment
  reads. The prefix is processed in bounded chunks.
