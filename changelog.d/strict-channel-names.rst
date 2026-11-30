**Report unknown channel names in modern record readers**

``read_record`` and ``read_signal_values`` now raise ``ValueError`` when a
requested ``channel_names`` entry is absent from the source header. Pass
``missing_channels="ignore"`` to skip missing names when at least one name
matches. A name defined in a variable-layout header is accepted even when
absent from the selected segments. Legacy ``rdrecord`` is unchanged.
The new readers also reject duplicate channel selections and a bare string
for ``channel_names`` with clear errors, and suggest a record stem or header
file when given a ``.dat`` filename.
``warn_empty``, which was available on the new readers in 5.10.0, has been
removed from their signatures. It remains available on legacy ``rdrecord``.
The new readers accept lists, tuples, ranges, and one-dimensional NumPy arrays
for channel selection.
