**Shift the selected start time of RecordData**
  ``RecordData.shift_time(datetime.timedelta(...))`` returns an independent
  result with a shifted start date and time. Complete timestamps move
  together, time-only values wrap within the day, and date-only values accept
  whole-day shifts and gain midnight so they can be written. The source
  header retains its original timestamp; writing uses the shifted selected
  timestamp. Comments, annotations, and counter fields are unchanged.
