**Write new records directly from signal arrays**
  Add ``write_signals`` for physical or digital arrays, with explicit value
  kind and storage format. Digital masked arrays preserve missing samples;
  plain digital arrays require an explicit no-missing declaration.
  ``SignalRead.write`` now rejects physical values that convert to a format's
  missing-sample marker or fall outside its valid range before creating files,
  instead of silently writing a gap or raising ``IndexError``.
