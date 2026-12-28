**Fix writing flattened records with missing channels**
  ``write_record`` and ``Record.write`` no longer fail with ``KeyError`` when
  writing a flattened ``Record`` whose channels have missing formats, such as
  absent channels in variable-layout multi-segment records. Header defaults for
  ``adc_res`` now match the resolved output format, and invalid formats on
  digital ``Record`` objects raise ``ValueError`` before writing files.
