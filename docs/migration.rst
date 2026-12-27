.. _migration:

Migrating to WFDB-Python 7.0
============================

WFDB-Python now has readable names for its functions, arguments and
attributes, alongside the names inherited from the WFDB C tools. This page
lists the changes that can break existing code in 7.0 and 6.0, maps the older
names to the newer ones, and lists the differences that matter when
switching.

Upgrading from 6.x to 7.0
-------------------------

WFDB-Python 7.0 follows version 2.0.0 of the WFDB specification. These
changes can break code written for 6.x:

.. list-table::
   :header-rows: 1
   :widths: 45 55

   * - Change
     - What to do
   * - ``physionet``, ``aiohttp`` and ``matplotlib`` are no longer installed
       with ``wfdb``. A function that needs one of them raises an
       ``ImportError`` that names the extra to install.
     - Install ``wfdb[cloud]`` to read ``physionet://`` URIs and HTTP URLs
       and to download from PhysioNet, ``wfdb[plot]`` to plot, or
       ``wfdb[all]`` for the same packages as before.
   * - Header comments keep the space after the ``#``, as the specification
       says, so ``# Age: 63`` gives ``" Age: 63"`` rather than
       ``"Age: 63"``.
     - Call ``strip()`` on a comment before matching its start, such as
       ``comment.strip().startswith("<age>")``.
   * - ``read_wav`` returns the samples of a .wav file as stored, as
       ``wav2mit`` does. It used to divide 16-bit samples by 32.
     - Expect ``d_signal`` of a 16-bit file to be 32 times larger than
       before.
   * - ``rdrecord`` and ``rdsamp`` raise ``ValueError`` when ``channels`` or
       ``channel_names`` selects the same channel more than once.
       Multi-segment records used to return the repeated channels.
     - Select each channel once, and index the columns of the returned
       signals to repeat one.
   * - The writers reject record and segment names that are longer than 50
       characters, contain characters other than ASCII letters, digits,
       underscores and hyphens, or start with a hyphen. ``wrsamp`` and
       ``Record.wrsamp`` also reject empty units, ADC gains that are infinite
       or NaN, and comments that contain tabs or line breaks.
     - Rename such records, and remove tabs and line breaks from comments.
   * - Checksums are written as signed 16-bit numbers (-32768 to 32767), as
       WFDB C writes them, rather than 0 to 65535.
     - Compare checksums modulo 65536, as WFDB C and WFDB Python do. Files
       written before still read without checksum errors.
   * - ``processing.sigavg`` is deprecated, and emits a
       ``DeprecationWarning``.
     - Use ``processing.average_beats`` (see `Averaging beats`_).
   * - The internal read and write steps of ``Record`` and ``MultiRecord``
       have leading-underscore names. Their former names emit a
       ``DeprecationWarning``.
     - Use the public methods, such as ``write``, ``wrheader`` or
       ``calc_checksum``, or the newer functions.

Header files written with ``header_encoding="json"`` can only be read by
software that follows version 2.0.0 of the specification. WFDB-Python 6.x and
WFDB C 10.7 do not read them, so keep the default classic headers for records
that older software needs to read.

Upgrading from 5.x to 6.0
-------------------------

The 6.0 release changes the recently introduced selected-record API:

.. list-table::
   :header-rows: 1

   * - 5.18.0
     - 6.0
   * - ``read_signals(path, layout=...)`` returns ``RecordData``.
     - ``read_record(path, layout=...)`` returns ``RecordData``.
   * - ``read_record(path, layout=...)`` returns a mutable ``Record`` or
       ``MultiRecord``.
     - Use ``rdrecord`` for a mutable ``Record`` or ``MultiRecord``.
   * - ``read_record(..., combine_segments=False)`` returns a ``MultiRecord``.
     - Use ``read_segments`` for a ``SegmentedRecordData`` with uncombined
       segments, or ``rdrecord(..., m2s=False)`` for a mutable ``MultiRecord``.
   * - ``wfdb.SignalRead`` and ``wfdb.io.SignalRead`` are deprecated aliases.
     - Use ``RecordData``. The private ``wfdb.io.signal_values.SignalRead``
       alias remains so older pickles can load.

``read_signals`` is removed without a 5.x warning because its replacement
only starts returning ``RecordData`` in 6.0. The legacy API remains available,
including ``rdrecord``, ``rdsamp``, ``rdheader``, ``wrsamp``, ``Record`` and
``MultiRecord``. Existing deprecation warnings stay; there is no planned
removal date for these legacy names.

The older names keep working, so you can switch one call at a time. Calling a
legacy function, such as ``rdrecord`` or ``Record.wrsamp``, emits a
``DeprecationWarning`` that names its replacement. Python shows these
warnings in scripts, notebooks and test suites, but not by default when the
call comes from another installed package. The legacy names will remain
available in 6.0; their eventual removal has not been scheduled. Names whose
replacement does not yet cover every
use do not warn: ``rdheader``, the module-level ``wrsamp`` and ``wrann``,
``mrgann``, ``dl_files`` and ``MultiRecord.wrsamp``. Nor do the legacy
attribute and argument names. Legacy readers still accept ``pn_dir`` with a
``FutureWarning``; newer readers require a complete path or URI (see
`Remote sources`_).

To find the calls that need updating, run your code or tests with
deprecation warnings shown as errors, for example
``python -W error::DeprecationWarning script.py``.

Code that used 5.x ``read_record`` will now receive ``RecordData``. Its
signal values live in ``signals.values``; ``kind`` and ``layout`` determine
which form is loaded. The common field changes are:

.. list-table::
   :header-rows: 1

   * - 5.x mutable ``Record``
     - 6.0 ``RecordData``
   * - ``p_signal`` or ``d_signal``
     - ``signals.values`` with ``kind="physical"`` or ``"digital"`` and
       ``layout="uniform"``.
   * - ``e_p_signal`` or ``e_d_signal``
     - ``signals.values`` with ``layout="expanded"``. Each channel is a
       separate one-dimensional array.
   * - ``fs``, ``n_sig``, ``sig_len``
     - ``metadata.fs``, ``metadata.n_signals``, ``metadata.n_frames``.
   * - ``sig_name``, ``units``
     - ``[s.name for s in metadata.signals]`` and
       ``[s.units for s in metadata.signals]``.
   * - Assigning metadata or replacing arrays
     - Use ``with_channels``, ``with_comments``, ``with_calibration``,
       ``shift_time``, ``select``, or ``with_values``.
   * - ``rec.wrsamp()``
     - ``write_record(path, data)`` or ``data.write(path)``.

If you need to assign legacy fields directly, use ``rdrecord`` to get a
mutable ``Record``. In 6.0, attempts to access common legacy fields on
``RecordData`` raise ``AttributeError`` with the corresponding replacement.


A first example
---------------

Reading part of a record and its annotations from PhysioNet, then writing a
copy:

.. code-block:: python

    # Legacy API
    from pathlib import Path

    import wfdb

    Path("output").mkdir(exist_ok=True)
    record = wfdb.rdrecord("100", pn_dir="mitdb/1.0.0", sampto=3600)
    annotation = wfdb.rdann("100", "atr", pn_dir="mitdb/1.0.0", sampto=3600)
    record.wrsamp(write_dir="output")
    annotation.wrann(write_fs=True, write_dir="output")

.. code-block:: python

    # Newer API
    from pathlib import Path

    import wfdb

    Path("output").mkdir(exist_ok=True)
    record = wfdb.read_record(
        "physionet://mitdb/1.0.0/100", layout="uniform", stop=3600
    )
    annotation = wfdb.read_annotations(
        "physionet://mitdb/1.0.0/100.atr", stop=3600
    )
    wfdb.write_record("output/100", record)
    wfdb.write_annotations("output/100.atr", annotation)

The newer functions take one path or URI as their first argument, use
``start`` and an exclusive ``stop`` for sample ranges, and accept their other
options as keywords.

``read_record(kind="digital")`` returns a ``RecordData`` whose
``signals.values`` are NumPy masked arrays. Existing code that compares them with a
format-specific missing marker should use
``np.ma.getmaskarray(read.signals.values)`` instead. An expanded read has one
masked array per channel. ``np.asarray`` and ``.data`` discard the mask, so
handle gaps before passing digital values to code that expects plain arrays.
``RecordData.write`` preserves masked gaps and may require ``formats=`` when
the loaded segments disagree about a channel's storage format.

``RecordData`` also supports validated edits. ``select`` chooses frames and
channels from the loaded view; ``with_values`` replaces samples without
changing its shape. ``with_channels`` corrects names or units,
``with_comments`` replaces comments, and ``shift_time`` moves the selected
start date or time. Each returns an independent result and retains the source
header as provenance. For digital values, ``with_calibration`` requires an
explicit choice: ``mode="rescale"`` changes the stored integers to preserve
physical values, while ``mode="reinterpret"`` keeps the integers and changes
their physical meaning. For physical values, choose ``adc_gain`` and
``baseline`` together when calling ``write_record`` or ``RecordData.write``.
The writer derives initial values and signed checksums from the encoded
samples, so those header declarations can differ from the source after an
edit, smoothing, or skew alignment.

For example::

    data = wfdb.read_record("100", kind="physical", layout="uniform")
    data = data.select(start=100, stop=1100)
    data = data.with_channels(names=["Lead II", "Lead V5"])
    wfdb.write_record("output/copy", data)

``read_segments`` returns a ``SegmentedRecordData`` when the original segment
boundaries matter. Its entries retain their order and frame positions;
``~`` gaps have no data, and real segments contain ``RecordData`` values.
The segments are loaded eagerly. ``read_record`` always returns one combined
``RecordData``; use ``read_segments`` to retain source boundaries.

``shift_time`` leaves the source header, comments, annotations, and counter
fields unchanged. Check those separately when preparing de-identified data.

For new arrays, use ``write_signals``. It requires ``kind`` and ``formats``
explicitly and writes one single-segment record. A plain digital array must
declare ``missing="none"``; a masked array carries its missing positions.
For example::

    wfdb.write_signals(
        "output/new_record", values, fs=250, kind="physical", formats="16",
        channel_names=["I", "II"], units=["mV", "mV"]
    )

Physical values use ``NaN`` for gaps. When gain and baseline are omitted,
``write_signals`` calculates them from the values; writing chunks separately
can therefore give them different calibration. For expanded values, pass one
array per channel and give ``samples_per_frame`` explicitly. The new writer
requires nonempty, unique channel names, even when the source file allowed
blank or duplicate names.
Passing a masked array to ``pd.DataFrame`` can upcast integer columns to
floating columns with ``NaN``. Use a nullable integer dtype such as
``pd.Series(values[:, 0], dtype="Int16")`` to retain integers and gaps.
Choose a dtype wide enough for the channel's format: ``Int32`` for format 24
or 32, for example.
``iter_dataframes(kind="digital")`` returns nullable integer columns with
``pd.NA`` for detected missing samples. Code that compares its DataFrame cells
to a format-specific marker should use ``pd.isna(cell)`` instead.
``Record.to_dataframe()`` retains its integer columns and marker values.


Functions
---------

.. list-table::
   :header-rows: 1
   :widths: 32 34 34

   * - Legacy
     - Newer
     - Notes
   * - ``rdrecord``
     - ``read_record``
     - Returns ``RecordData`` with fixed metadata and editable signal values.
       Use ``rdrecord`` when the mutable ``Record`` is needed.
   * - ``rdsamp``
     - ``read_record``
     - Returns a ``RecordData`` with ``signals`` and ``metadata`` rather than
       an ``(array, fields)`` pair. ``layout`` is required.
   * - ``rdheader``
     - ``read_header``
     - Returns an immutable ``SingleSegmentHeader`` or
       ``MultiSegmentHeader``. ``read_channel_header`` gives the
       channel-defining header for both record forms, and
       ``read_multi_segment_headers`` gives the master and channel headers of
       a multi-segment record. ``rdheader(..., rd_segments=True)``, which
       returns a mutable ``MultiRecord`` with every segment header, has no
       direct replacement, so ``rdheader`` does not warn.
   * - ``rdann``
     - ``read_annotations``
     - Takes an annotation filename such as ``"100.atr"``, or a record path
       with ``annotator="atr"``.
   * - ``wrsamp``, ``Record.wrsamp``
     - ``write_signals(path, values, ...)``, ``write_record(path, record)``,
       ``Record.write(path)``
     - Writes to a complete destination path or ``.wfdb`` archive, and leaves
       the source object unchanged. Use ``write_signals`` for new arrays or
       ``write_record`` for an existing ``Record``. For records with nonzero
       skew, the newer record writers require
       ``signal_alignment="aligned"`` or ``"raw"``; ``wrsamp`` still infers
       the alignment from the read.
   * - ``wrann``, ``Annotation.wrann``
     - ``write_annotations(path, annotation)``, ``Annotation.write(path)``
     - The path includes the annotator extension, such as ``"out/100.atr"``.
       The module-level ``wrann`` takes arrays directly; with the newer API,
       build an ``Annotation`` first. It does not warn.
       The newer writers store the sampling frequency by default
       (``write_fs=True``), whereas ``Annotation.wrann`` does not. Pass
       ``write_fs=False`` to get the legacy output.
   * - ``mrgann``
     - ``merge_annotations(first, second)``
     - Merges two ``Annotation`` objects in memory and returns a new one.
       ``mrgann`` remains for its replace, delete and channel-remapping modes.
   * - ``dl_database``
     - ``download_records``
     - Downloads the files of WFDB records listed in ``RECORDS``, and returns
       the saved paths. Annotations are included only when requested.
   * - ``get_record_list``
     - ``list_records``
     - Expands nested ``RECORDS`` folders into record names.
   * - ``get_dbs``
     - ``list_databases``
     - Returns ``physionet`` ``PublishedProject`` objects with each database's
       slug, version, title, and access policy.
   * - ``show_ann_labels``, ``show_ann_classes``
     - ``show_annotation_labels``, ``show_annotation_classes``
     - Same output.
   * - ``processing.Comparitor``
     - ``processing.Comparator``
     - The same class under its corrected spelling.
   * - ``processing.sigavg``
     - ``processing.average_beats(record, annotations)``
     - Averages a record and annotations that are already in memory, and
       returns an ``AverageBeat`` for each channel. See
       `Averaging beats`_.

``dl_files`` has no newer name. To download a whole PhysioNet project,
including files other than WFDB records, use ``physionet.download``.


Reading arguments
-----------------

.. list-table::
   :header-rows: 1
   :widths: 34 34 32

   * - Legacy
     - Newer
     - Notes
   * - ``record_name`` (and ``extension`` for ``rdann``)
     - ``path``
     - A local path, ``.hea`` or annotation filename, URI, or local ``.wfdb``
       archive. See `Remote sources`_.
   * - ``sampfrom``, ``sampto``
     - ``start``, ``stop``
     - ``stop`` is exclusive, as ``sampto`` is.
   * - ``physical=True`` or ``False``
     - ``kind="physical"`` or ``"digital"``
     -
   * - ``smooth_frames=True`` or ``False``
     - ``layout="uniform"`` or ``"expanded"``
     - ``read_record`` requires ``layout``.
   * - ``m2s``
     - ``read_segments``
     - ``read_record`` always combines segments. ``read_segments`` returns a
       ``SegmentedRecordData`` with each source segment preserved.
       ``rdrecord(..., m2s=False)`` still returns a mutable ``MultiRecord``.
   * - ``return_res``
     - ``resolution``
     - Selects the numeric width in bits.
   * - ``shift_samps``
     - ``relative_samples``
     - ``read_annotations`` only.
   * - ``return_label_elements``
     - ``label_fields``
     - ``read_annotations`` only.
   * - ``warn_empty``
     - Removed
     - The newer readers raise an error instead (see `Behaviour differences`_).
   * - ``pn_dir``
     - A ``physionet://`` or HTTP URL in ``path``
     - See `Remote sources`_.

``ignore_skew=True`` becomes ``signal_alignment="raw"`` on ``read_record``
and ``iter_dataframes``. Their default is ``"aligned"``.
The legacy ``rdrecord`` keeps ``ignore_skew``. ``channels``,
``channel_names`` and ``force_channels`` keep their names.

``iter_dataframes`` retains its name and ``chunk_size``. Replace
``sampfrom``/``sampto`` with ``start``/``stop``, ``physical=False`` with
``kind="digital"``, ``ignore_skew=True`` with ``signal_alignment="raw"``,
``return_res`` with ``resolution``, and ``pn_dir`` with a complete
``physionet://`` URI in ``path``. It always returns uniform DataFrames,
averaging channels with multiple samples per frame; there is no ``layout``
argument. Use ``read_record`` with ``layout="expanded"`` when every channel
sample is needed.


Record attributes
-----------------

The newer names refer to the same stored values as the older ones, so either
can be read or assigned. Assignments through the newer names are checked, for
example that a count is a non-negative integer or that ``formats`` contains
known format codes; ``signal_names`` is a plain alias of ``sig_name``.

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Legacy
     - Newer
   * - ``p_signal``, ``d_signal``
     - ``physical_signals``, ``digital_signals``
   * - ``e_p_signal``, ``e_d_signal``
     - ``expanded_physical_signals``, ``expanded_digital_signals``
   * - ``sig_name``
     - ``signal_names``
   * - ``n_sig``
     - ``n_signals``
   * - ``sig_len``
     - ``n_frames`` (base sample frames)
   * - ``samps_per_frame``
     - ``samples_per_frame``
   * - ``fmt``
     - ``formats``

Some newer properties have no legacy equivalent. A ``Record`` has
``metadata``, a snapshot of its current signals. Records read from files,
both ``Record`` and ``MultiRecord``, have ``source_header``,
``source_signal_header`` and ``source_selection``, which describe what was
read. A ``MultiRecord`` also has ``segment_views``, but not ``metadata``.


Legacy Record objects
---------------------

``rdrecord`` and ``rdheader`` return a mutable ``Record`` or ``MultiRecord``,
whose fields can be assigned directly. Prefer ``read_record`` and the
``RecordData`` methods for new code; these notes are for code that still uses
the mutable objects.

A ``Record`` can hold physical and digital arrays at the same time
(``p_signal``, ``d_signal``, ``e_p_signal`` and ``e_d_signal``). They are
independent: editing one does not update the others. ``wrsamp(expanded=False)``
writes ``d_signal`` if it is present, and otherwise converts ``p_signal``;
``wrsamp(expanded=True)`` uses ``e_d_signal`` before ``e_p_signal``. So if you
edit physical values after loading a digital array, refresh the digital array
before writing:

.. code-block:: python

    record = wfdb.rdrecord("sample-data/100", sampto=10)
    record.d_signal = record.adc()
    record.p_signal[0, 0] = 0.0
    record.set_d_features(do_adc=True)
    record.wrsamp(write_dir="output")

For expanded values, call ``set_d_features(do_adc=True, expanded=True)`` and
``wrsamp(expanded=True)``. ``to_dataframe()`` uses the first array present, in
the order ``p_signal``, ``d_signal``, ``e_p_signal``, ``e_d_signal``, and keeps
the format's missing-sample marker in digital values.

The array that is written must agree with ``n_sig`` and the per-channel
fields. If you remove channels from it, select the same channels when reading,
or update the fields too. ``wrsamp`` also needs ``n_sig`` to be set, whereas
``write_record`` and ``Record.write`` work it out from the array. Writing a
flattened multi-segment ``Record`` can change signal formats that cannot be
combined to format 32.

``wrsamp`` raises ``IndexError``, without a warning, for values outside the
range of the format (for format 212, -2048 to 2047). Unlike the newer writers,
it accepts digital -2048 in format 212, which then reads back as a missing
sample. The ``fields`` dictionary returned by ``rdsamp`` cannot be passed to
``wrsamp``, because it holds fields such as ``sig_len`` that ``wrsamp`` does
not take, and it does not keep the signal formats.

``RecordData.to_legacy_record()`` converts a ``RecordData`` to a ``Record`` by
copying its values, which can be slow for a large record. A ``Record`` from
``rdrecord`` has ``metadata``, an immutable snapshot of its current fields,
and the same ``source_header``, ``source_signal_header`` and
``source_selection`` as a ``RecordData``. These are ``None`` for a record built
in memory, read with ``rdheader``, or restored from a pickle. A
``MultiRecord`` has ``segment_views``, a snapshot of its ``seg_name`` and
``seg_len`` lists, which is ``None`` while those lists are incomplete.


Annotation attributes
---------------------

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Legacy
     - Newer
   * - ``sample``
     - ``sample_indices``
   * - ``symbol``
     - ``symbols``
   * - ``subtype``
     - ``subtypes``
   * - ``chan``
     - ``channels``
   * - ``num``
     - ``numbers``
   * - ``aux_note``
     - ``notes``
   * - ``label_store``
     - ``label_codes``
   * - ``description``
     - ``descriptions``
   * - ``ann_len``
     - ``n_annotations`` (read-only, always ``len(sample_indices)``)


Processing arguments
--------------------

Processing functions accept the newer argument names alongside the older ones.

.. list-table::
   :header-rows: 1
   :widths: 30 30 40

   * - Legacy
     - Newer
     - Where
   * - ``sig``
     - ``signal``
     - ``find_peaks``, ``find_local_peaks``, ``correct_peaks``,
       ``shift_peaks``, ``normalize_bound``, ``smooth``, ``XQRS``,
       ``xqrs_detect``, ``gqrs_detect``
   * - ``d_sig``
     - ``digital_signal``
     - ``gqrs_detect``
   * - ``peak_inds``
     - ``peak_indices``
     - ``correct_peaks``, ``shift_peaks``
   * - ``qrs_inds``
     - ``qrs_indices``
     - ``compute_hr``, and ``XQRS.qrs_indices`` for the detected indices
   * - ``qrs_locs``
     - ``qrs_locations``
     - ``calc_rr``, whose input may be in samples or seconds
   * - ``sig_len``
     - ``n_samples``, ``n_frames``
     - ``compute_hr``, ``bxb``
   * - ``sampfrom``, ``sampto``
     - ``start``, ``stop``
     - ``XQRS.detect``, ``xqrs_detect``. ``stop=None``, the default, is the
       end of the signal, as ``sampto="end"`` is.


Averaging beats
---------------

``processing.sigavg`` reads the record and the annotations itself. For
``processing.average_beats``, read them first:

.. code-block:: python

    # Legacy API
    from wfdb.processing import sigavg

    table = sigavg("sample-data/100", "atr", stop_range=0.1, return_df=True)

.. code-block:: python

    # Newer API
    import wfdb
    from wfdb.processing import average_beats

    record = wfdb.read_record("sample-data/100", layout="uniform")
    annotations = wfdb.read_annotations("sample-data/100.atr")
    beats = average_beats(record, annotations, stop=0.1)
    beats["MLII"].times, beats["MLII"].average

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - ``sigavg``
     - ``average_beats``
   * - ``pn_dir``
     - Pass a ``physionet://`` path to the readers (see `Remote sources`_).
   * - ``start_time``, ``stop_time``
     - Read the part of the record with ``start`` and ``stop``, in samples.
       With a later ``start``, read the annotations with the same ``start``
       and ``relative_samples=True``.
   * - ``start_range``, ``stop_range``
     - ``start``, ``stop``. The window includes both ends, whereas
       ``sigavg`` leaves out the sample at ``stop_range``.
   * - ``ann_type``
     - ``labels``. The default ``None`` selects all beats, as
       ``ann_type="all"`` does.
   * - ``return_df``, ``verbose``
     - No printed output or table. Each ``AverageBeat`` holds the times, the
       average, the number of beats and the units of one channel.

``average_beats`` leaves out samples that are missing or outside the record,
whereas ``sigavg`` counts those outside the record as zero.


Remote sources
--------------

Newer readers do not accept ``pn_dir``. Legacy readers still accept it with
a ``FutureWarning`` that suggests the equivalent path when one can be formed.
Put the source in the path instead:

.. list-table::
   :header-rows: 1
   :widths: 50 50

   * - Legacy
     - Newer
   * - ``rdrecord("100", pn_dir="mitdb/1.0.0")``
     - ``read_record("physionet://mitdb/1.0.0/100", layout="uniform")``
   * - ``rdrecord("100", pn_dir="mitdb")``
     - ``read_record("physionet://mitdb/latest/100", layout="uniform")``;
       pin a version for reproducible results
   * - ``set_db_index_url(url)`` with ``pn_dir``
     - A complete HTTP URL, such as
       ``read_record("https://mirror.example.org/mitdb/100", layout="uniform")``

When ``pn_dir`` has no version, the latest version is looked up on PhysioNet
once per database and used until the program ends, and the warning suggests
``latest``. If the database index URL has been changed with
``set_db_index_url``, legacy calls read from that server, but a lookup of the
latest version still asks PhysioNet, so give a version, or use a complete
HTTP URL.

See :ref:`reading-from-physionet` and :ref:`reading-from-custom-http-server`.
Cloud storage URIs such as ``s3://`` and local ``.wfdb`` archives work the
same way as before. ``.wfdb`` archives can also be read from supported cloud
URIs, HTTP URLs with byte-range support, and ``physionet://`` URIs.


Behaviour differences
---------------------

The newer functions are stricter in a few places, so that mistakes fail
clearly instead of producing surprising results:

- ``read_record`` raises ``ValueError`` for channel names
  that are not in the record, listing the available names. Pass
  ``missing_channels="ignore"`` to skip them, as ``rdrecord`` does. Duplicate
  channels, an empty selection, or a single name passed as a string also
  raise errors.
- ``read_record`` returns the same container type whatever the number of
  channels: a 2D array for ``layout="uniform"``, and a tuple of 1D arrays for
  ``layout="expanded"``. For one channel, use ``values[:, 0]`` or
  ``values[0]``.
- ``write_record`` and ``Record.write`` check that ``n_signals``,
  ``n_frames``, the selected signal array and the per-channel fields agree
  before writing, and list every mismatch. To write a subset of channels,
  select them when reading with ``read_record(..., channels=[...])``.
- ``merge_annotations`` uses an exclusive ``stop``, whereas ``mrgann``'s
  ``end_ann`` is inclusive.
- ``read_annotations`` rejects record and signal filenames, such as
  ``"100.hea"``, as annotation files.
