**Use only QRS annotations as reference beats in benchmark_mitdb**
  ``benchmark_mitdb`` now selects reference beats by annotation type. Previously
  it discarded the first annotation and counted all others, including rhythm
  changes and noise markers, as beats.
