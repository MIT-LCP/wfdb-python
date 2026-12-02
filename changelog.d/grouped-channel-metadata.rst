Add ``Record.metadata.channels``, a fresh immutable grouping of each channel's
logical metadata and current storage fields. The existing mutable Record
attributes remain authoritative; source provenance remains in
``source_header``. Skew is excluded from the grouped storage view because
legacy ``Record.skew`` does not identify whether loaded values are aligned.
