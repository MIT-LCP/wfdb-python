**Reject repeated channels in rdrecord**
  ``rdrecord`` and ``rdsamp`` now raise ``ValueError: channels must not
  contain duplicates`` when ``channels`` or ``channel_names`` selects the same
  channel more than once, as ``read_record`` does. They failed with an unclear
  ``TypeError`` instead.
