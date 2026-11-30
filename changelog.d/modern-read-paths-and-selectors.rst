**Make modern record reads less ambiguous**

``read_record``, ``read_signal_values``, ``read_header``, and
``read_multi_segment_headers`` now accept complete ``.hea`` filenames as well
as record stems. ``read_record`` and ``read_signal_values`` now reject calls
that supply both ``channels`` and ``channel_names`` instead of silently
ignoring ``channels``. The legacy ``rdrecord`` behavior is unchanged.
