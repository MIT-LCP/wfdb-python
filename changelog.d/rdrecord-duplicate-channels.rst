**Reject repeated channels in rdrecord**
  ``rdrecord`` and ``rdsamp`` now raise a ``ValueError`` when ``channels`` or
  ``channel_names`` selects the same channel more than once, as ``read_record``
  does. Single-segment records failed with an unclear ``TypeError`` instead.
  Multi-segment records used to return the repeated channels and now raise the
  error too; index the columns of the returned signals to repeat a channel.
