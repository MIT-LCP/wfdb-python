**Sort two-column CSV events by onset in csv2ann**
  ``csv2ann`` now sorts events from two-column CSV files by onset while
  preserving the file order of events that share an onset, matching
  three-column CSV files. Unsorted two-column files used to fail when
  writing an annotation file or return unsorted annotations with
  ``record_only=True``.
