**Remove extra detections next to the first and last beat**
  ``processing.correct_beats`` removed an extra detection in the middle of a
  record but kept one next to the first or last beat, because the local
  median RR interval was padded by repeating the first and last intervals.
  The window now reflects at the ends of the record, so the median comes from
  the intervals around the beat rather than from the short interval itself.
