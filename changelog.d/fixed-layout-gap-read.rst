**Read fixed-layout records with empty segments**
  ``read_signals`` now returns missing samples for ``~`` gaps in fixed-layout
  multi-segment records, including windows entirely inside a gap. A record
  containing only gaps raises a clear ``ValueError`` because it has no signal
  header to define its channels.
