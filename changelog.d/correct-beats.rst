**Remove extra beats and fill missed beats with correct_beats**
  ``processing.correct_beats`` takes an ECG signal and the beats detected in
  it, and removes extra detections, such as T waves or noise detected as
  beats. Premature beats are kept. With ``fill_missed=True``, it also adds
  beats where one was missed, if the signal shows a beat there. On the
  MIT-BIH Arrhythmia Database, it reduced the false detections of
  ``gqrs_detect`` from 471 to 280.
