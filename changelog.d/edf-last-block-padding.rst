**Pad each signal in the last EDF data block**
  ``wfdb_to_edf`` now pads each signal's part of the last data block, when
  the record does not fill it, as ``mit2edf`` does. It padded the end of the
  file instead, so every signal after the first was read from the wrong place
  in the last block. The data blocks now match those of ``mit2edf``.
