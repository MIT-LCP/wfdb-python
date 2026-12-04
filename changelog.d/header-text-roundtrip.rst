**Preserve Unicode and comment text in WFDB headers**
  Header reads now decode each whole file as UTF-8, falling back to Latin-1
  when the bytes are not valid UTF-8. Local, cloud, PhysioNet, and ``.wfdb``
  archive sources use the same rule instead of silently dropping bytes or
  interpreting UTF-8 as Latin-1. A Latin-1 source written again uses UTF-8.
  Comments now retain leading and trailing spaces and ``#`` characters after
  the comment marker. ``RecordData.with_channels`` and ``with_comments``
  accept printable Unicode and comments with edge spaces or ``#``. Existing
  code reading non-ASCII headers or comments may now receive different text.
