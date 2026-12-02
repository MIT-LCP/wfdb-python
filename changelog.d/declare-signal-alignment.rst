Add a per-write ``signal_alignment`` option to ``write_record``,
``Record.write``, and ``Record.wrsamp``. A caller can write replacement raw
values with source skew or already aligned values without changing the input
record's skew state.
