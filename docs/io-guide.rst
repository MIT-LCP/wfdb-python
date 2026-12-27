I/O Guide
=========

How to read, write, check and download WFDB records and annotations. Each
function and class is described in full in the :doc:`I/O API reference <io>`.
If you are updating code that uses ``rdrecord``, ``wrsamp`` or other older
names, see :doc:`migration`.

The examples read the sample records in the ``sample-data`` directory of the
`development repository <https://github.com/MIT-LCP/wfdb-python>`_.

.. contents:: On this page
    :local:
    :depth: 1


Reading Records
---------------

``read_record`` reads a record, or part of one, and returns a ``RecordData``
with the signal values and their metadata:

.. code-block:: python

    import wfdb

    record = wfdb.read_record("sample-data/100", layout="uniform", stop=3600)
    record.signals.values.shape  # (3600, 2): frames by channels
    record.metadata.fs  # 360
    [signal.name for signal in record.metadata.signals]  # ['MLII', 'V5']

The path is a record stem such as ``sample-data/100``, a ``.hea`` filename, a
``.wfdb`` archive, or a URI (see `Source Locations`_). Multi-segment records
are combined into one record (see `Multi-Segment Records`_). The other
arguments choose what to read:

``layout``
    Required. ``"uniform"`` gives one value per channel per frame, averaging
    the samples of channels that have several samples per frame.
    ``"expanded"`` keeps every sample.
``kind``
    ``"physical"`` (the default) for floating-point values in physical units,
    or ``"digital"`` for the stored integers.
``start``, ``stop``
    The first frame to read, and the frame after the last one.
``channels``, ``channel_names``
    The channels to read, by index or by name, in the order given.

A channel name that is not in the record raises ``ValueError``, listing the
names that are. Pass ``missing_channels="ignore"`` to read only the names that
match. A repeated channel, an empty selection, or a single name passed as a
string also raise an error.

Signal values
~~~~~~~~~~~~~

``record.signals.values`` is a 2D array, frames by channels, for
``layout="uniform"``, and a tuple of 1D arrays, one per channel, for
``layout="expanded"``. In an expanded read, channel ``i`` has
``n_frames * samples_per_frame[i]`` values, at ``metadata.fs *
samples_per_frame[i]`` samples per second. The container is the same whatever
the number of channels, so to get the values of one channel:

.. code-block:: python

    expanded = wfdb.read_record(
        "sample-data/mixedsignals", channels=[0], layout="expanded"
    )
    channel = expanded.signals.values[0]

    uniform = wfdb.read_record(
        "sample-data/mixedsignals", channels=[0], layout="uniform"
    )
    channel = uniform.signals.values[:, 0]

Missing samples are ``NaN`` in physical values. Digital values are NumPy
masked arrays, in which missing samples are masked:

.. code-block:: python

    import numpy as np

    record = wfdb.read_record("sample-data/100", layout="uniform", kind="digital")
    values = record.signals.values
    missing = np.ma.getmaskarray(values)
    valid = values.compressed()

Use the mask to find gaps, rather than comparing values with a format's
missing-sample marker such as ``-32768``. ``np.asarray(values)``,
``values.data`` and many SciPy functions discard the mask, so handle gaps
before passing digital values to them.

``to_physical()`` and ``to_digital()`` convert a record to the other kind,
and return new arrays in the same layout. ``resolution`` sets the number of
bits of the values: 8, 16, 32 or 64 for digital values, and 16, 32 or 64 for
physical values.

.. code-block:: python

    record = wfdb.read_record(
        "sample-data/mixedsignals", kind="digital", layout="expanded"
    )
    physical = record.to_physical()
    assert physical.signals.kind == "physical"

Metadata and source
~~~~~~~~~~~~~~~~~~~

``record.metadata`` is an immutable ``RecordMetadata`` that describes the
values that were read: the sampling frequency, number of frames and signals,
start date and time, comments, and for each channel its name, units and
calibration (``signals``) and its storage, such as the format (``channels``).

The record also says where it came from. ``source_header`` is the header of
the record that was read, before any selection, and ``source_selection``
gives the frames that were read, as ``start`` and ``stop`` in the source
record, and the channels. For a multi-segment record, ``source_signal_header``
is the header that defines the channels, and ``source_segments`` lists the
segments that the frames came from.

Plotting
~~~~~~~~

``record.plot()`` plots the signals, with annotations if given, and needs the
``plot`` extra (``pip install "wfdb[plot]"``). Masked digital samples appear
as gaps:

.. code-block:: python

    annotation = wfdb.read_annotations("sample-data/100.atr", stop=3600)
    record = wfdb.read_record("sample-data/100", layout="uniform", stop=3600)
    figure = record.plot(annotation=annotation, return_fig=True)


Reading Headers
---------------

To read the description of a record without its samples, use
``read_header``. It returns an immutable ``SingleSegmentHeader``, whose
``signals`` describe each signal, or ``MultiSegmentHeader``, whose
``segments`` list the segments. ``n_frames`` is ``None`` when the header does
not give the number of frames. Header files are read in either encoding,
classic or JSON (see `JSON Header Files`_).

.. code-block:: python

    multi = wfdb.read_header("sample-data/multi-segment/041s/041s")
    assert isinstance(multi, wfdb.MultiSegmentHeader)
    first = wfdb.read_header(
        "sample-data/multi-segment/041s/" + multi.segments[0].name
    )
    assert isinstance(first, wfdb.SingleSegmentHeader)
    print(first.signals[0].name)

For a multi-segment record, ``read_header`` reads the main header only. Read a
segment's header by passing its path, or for a ``.wfdb`` archive, the archive
and ``segment=``:

.. code-block:: python

    multi = wfdb.read_header("041s.wfdb")
    first = wfdb.read_header("041s.wfdb", segment=multi.segments[0].name)

A ``~`` entry in the segments is a gap, and has no header.

``read_channel_header`` returns the header that defines the channels of a
single- or multi-segment record, or ``None`` if every segment is a gap. For a
variable-layout record that is the layout header, and for a fixed-layout
record, the first segment that is not a gap. Later segments can have different
calibration. ``read_multi_segment_headers`` reads both the main header and the
channel header of a multi-segment record:

.. code-block:: python

    header = wfdb.read_channel_header("sample-data/multi-segment/041s/041s")
    for signal in header.signals:
        print(signal.name, signal.units, signal.samples_per_frame)

    headers = wfdb.read_multi_segment_headers(
        "sample-data/multi-segment/s25047/s25047-2704-05-04-10-44"
    )
    assert headers.main_header.layout == "variable"
    assert headers.signal_reference.name == "3234460_layout"

Header text is read as UTF-8, or as Latin-1 if it is not valid UTF-8. New
headers are written as UTF-8. In a signal header, a baseline that is not given
is the ADC zero if that is given, and 0 otherwise. Other fields that are not
given, such as ``adc_zero``, ``adc_res`` and ``init_value``, are ``None``.


Editing a Record
----------------

The arrays in ``record.signals.values`` can be edited in place. The methods
below each return a new ``RecordData`` with its own arrays, and leave
``source_header`` unchanged, so it still describes the file that was read.

``select(start=..., stop=..., channels=...)``
    Selects frames and channels from the values as they are now, including
    any edits. ``channel_names`` can be given instead of ``channels`` when
    each name identifies one channel.
``with_values(values)``
    Replaces the values, keeping their kind, layout, shape and calibration.
    Physical values must be floating point, with ``NaN`` for missing samples.
    Digital values must be a masked integer array, or a plain integer array
    with ``missing="none"``. Digital values are checked against the range and
    missing-sample marker of each channel's format.
``with_channels(names=..., units=...)``
    Corrects the channel names or units. Names must be unique. Changing the
    units does not rescale the values: use it to correct a mislabelled header,
    not to convert units.
``with_comments(comments)``
    Replaces the header comments. A comment is written and read back as it is
    given, including any spaces at its start.
``with_calibration(adc_gain=..., baseline=..., mode=...)``
    Changes the calibration of digital values, with one value per channel.
    ``mode="reinterpret"`` keeps the stored integers, and so changes the
    physical values they represent. ``mode="rescale"`` changes the integers to
    keep the physical values as close as the new calibration allows, rounding
    halves to even, and fails if a value would not fit the channel's format.
    For physical values, choose the calibration when writing instead.
``shift_time(timedelta(...))``
    Moves the start date and time without changing the values. A time without
    a date wraps within the day. Comments and annotations are not changed, so
    review them separately when de-identifying a record.

.. code-block:: python

    record = wfdb.read_record("sample-data/100", layout="uniform")
    selected = record.select(start=100, stop=200, channels=[1, 0])
    edited = selected.with_values(selected.signals.values * 2)
    labeled = edited.with_channels(names=["ECG lead V5", "ECG lead II"])
    labeled = labeled.with_comments(["Reviewed for release"])

    digital = wfdb.read_record("sample-data/100", kind="digital", layout="uniform")
    corrected = digital.with_calibration(
        adc_gain=[200.0, 200.0], baseline=[1024, 1024], mode="reinterpret"
    )


Writing Records
---------------

Writing a record that was read
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

``write_record(path, record)``, or ``record.write(path)``, writes a
``RecordData`` to a new record. The last part of the path becomes the record
name, and the signal files are named after it:

.. code-block:: python

    from pathlib import Path

    import numpy as np

    Path("output").mkdir(exist_ok=True)
    original = wfdb.read_record("sample-data/100", layout="uniform", kind="digital")
    wfdb.write_record("output/100-copy", original)
    restored = wfdb.read_record("output/100-copy", layout="uniform", kind="digital")
    np.testing.assert_array_equal(restored.signals.values, original.signals.values)

The record that is written holds the values, channels and metadata of the
``RecordData``, not a copy of the source files. Digital values written in the
same format read back unchanged, and physical values within the precision of
the calibration. A multi-segment record that was read with ``read_record`` is
written as one record. The initial values and checksums in the header are
computed from the values that are written.

The path can also be a ``.wfdb`` archive (see `WFDB Archives`_) or a cloud
URI (see `Cloud Storage Access`_). The parent directory of a local path must
already exist.

Writing new signals
~~~~~~~~~~~~~~~~~~~

``write_signals`` writes a new single-segment record from arrays. Give the
sampling frequency, the kind of values, the format, and a name and units for
each channel:

.. code-block:: python

    values = np.array([[0.0, 1.0], [0.5, np.nan], [1.0, 0.0]])
    wfdb.write_signals(
        "output/new_record", values, fs=250, kind="physical", formats="16",
        channel_names=["I", "II"], units=["mV", "mV"],
    )

A 2D array, frames by channels, is uniform. A sequence of 1D arrays, one per
channel, is expanded, and needs ``samples_per_frame``. Physical values use
``NaN`` for missing samples. Digital values are a masked array, or a plain
integer array with ``missing="none"`` to say that no sample is missing. Channel
names must be unique and not empty.

For physical values, give ``adc_gain`` and ``baseline`` together, or leave
both out to have them chosen to fit the values of each channel. Records
written in chunks can then have different calibration. Digital values need
both.

Formats and calibration
~~~~~~~~~~~~~~~~~~~~~~~

The writers can write formats 80, 212, 16, 24, 32, 508, 516 and 524. A
``RecordData`` is written in the formats it was read in, when they can be
written and, for a multi-segment record, every segment agrees. Otherwise, pass
``formats="16"`` for every channel, or a list with one format per channel.

Channels in the FLAC formats (508, 516 and 524) are written to files of at most
8 channels, with the same ``samples_per_frame`` in each file when writing
expanded signals. A single signal file is named ``name.dat``; when channels are
split across several files, the writers name them ``name_0.dat``,
``name_1.dat`` and so on.

To change the calibration of physical values as they are written, pass
``adc_gain`` and ``baseline`` to ``write_record``, with one value per channel.
Gains must be positive and finite, and baselines signed 32-bit integers. For
digital values, change the calibration first with ``with_calibration``.

The stored values must fit the format. Physical values are converted with
``round(physical * adc_gain + baseline)``, and the writers raise
``ValueError`` if a value is outside the range of the format, rather than clip
or wrap it:

.. code-block:: python

    # -16 mV is below the range of format 212 at this gain and baseline
    wfdb.write_signals("output/out", np.array([[0.0], [-16.0]]), fs=360,
                       kind="physical", formats="212", channel_names=["II"],
                       units=["mV"], adc_gain=[200], baseline=[1024])
    # ValueError: physical channel 0 exceeds format 212's valid range
    # -2047 to 2047 after calibration

Format 212 stores 12-bit values, but -2048 marks a missing sample, so a value
that lands on -2048 also raises ``ValueError``. Write missing samples as
``NaN``, or as masked values for ``kind="digital"``, instead. The usable range
is -2047 to 2047, which at gain 200 adu/mV and baseline 1024 is -15.355 mV to
+5.115 mV.

Some PhysioNet databases, including the MIT-BIH Arrhythmia Database, were
digitized with an 11-bit ADC at gain 200 and baseline 1024, so their stored
samples lie in 0 to 2047 (-5.12 mV to +5.115 mV). Format 212 can store a
wider range at the same gain and baseline, so values below -5.12 mV still
write and read back correctly.

As an example of data that does not fit, in the St Petersburg INCART 12-lead
Arrhythmia Database (version 1.0.0, 75 records, lead II only, no missing
samples), converting to gain 200 and baseline 1024 puts 2,153,612 of
34,695,000 samples (6.21%) outside the range of format 212, and a further 27
samples land exactly on -2048. Choose a format and gain that cover the
physical range, let ``write_signals`` choose them, or requantize the values
yourself. The INCART documentation says gains vary from 250 to 1100 adu/mV,
but its header files use 240 to 1063 adu/mV, so always take the gain from the
header.

Skew
~~~~

When a channel has a nonzero skew, the writers need ``signal_alignment``, to
say whether the skew has already been applied to the values. Use
``"aligned"`` for a record read with the default alignment, including after
filtering or trimming its values, and ``"raw"`` for a record read with
``signal_alignment="raw"``:

.. code-block:: python

    aligned = wfdb.read_record(
        "sample-data/100skew", layout="uniform", kind="digital"
    )
    raw = wfdb.read_record(
        "sample-data/100skew", layout="uniform", kind="digital",
        signal_alignment="raw",
    )
    wfdb.write_record("output/100skew-aligned", aligned,
                      signal_alignment="aligned")
    wfdb.write_record("output/100skew-raw", raw, signal_alignment="raw")

``signal_alignment`` does not shift any values. A raw read that stops before
the end of the record lacks the samples needed to keep the skew, and cannot be
written with it.

Annotations with a record
~~~~~~~~~~~~~~~~~~~~~~~~~

``write_record``, ``RecordData.write`` and ``write_signals`` can write
annotation files with the record. Pass ``annotations``, a mapping of
annotator names to ``Annotation`` objects. Each is written next to the header
file, or into the archive when the path ends in ``.wfdb``, named after the
record with the annotator as its extension:

.. code-block:: python

    record = wfdb.read_record("sample-data/100", stop=2000, layout="uniform")
    annotation = wfdb.read_annotations("sample-data/100.atr", stop=2000)
    record.write("output/copy.wfdb", annotations={"atr": annotation})

    # copy.wfdb contains copy.hea, copy.dat and copy.atr
    annotation = wfdb.read_annotations("output/copy.wfdb", annotator="atr")

Every annotation is checked before any file is written. Sample numbers must
count from the start of the record that is written: for a record read from a
later ``start``, read the annotations with the same ``start`` and
``relative_samples=True``. If no annotation lies within the record,
``ValueError`` is raised, and if only some do, a warning is given.

JSON Header Files
~~~~~~~~~~~~~~~~~

Header files can be written in the JSON encoding of the WFDB specification by
passing ``header_encoding="json"`` to ``write_record``, ``RecordData.write``,
``write_signals``, ``write_segments`` or ``SegmentedRecordWriter``. The file is
still named ``.hea``, and the readers read either encoding:

.. code-block:: python

    record = wfdb.read_record("sample-data/100", layout="uniform", stop=3600)
    wfdb.write_record("output/100-json", record, header_encoding="json")
    header = wfdb.read_header("output/100-json")

Only software that follows version 2.0.0 or later of the specification reads
JSON header files. WFDB Python 6 and earlier, and WFDB C 10.7, do not, so keep
the default classic encoding for records that such software needs to read.


Multi-Segment Records
---------------------

A multi-segment record is made of segments, each a record of its own, and
``~`` gaps between them. In a variable-layout record, the channels can differ
between segments, and a zero-length layout segment at the start lists them
all.

Reading
~~~~~~~

``read_record`` combines the segments into one continuous ``RecordData``.
Gaps, and channels that are absent from a segment, are missing samples. In a
variable-layout record, channels are matched by name, and
``force_channels=True`` keeps requested channels that have no samples in the
selected segments:

.. code-block:: python

    path = "sample-data/multi-segment/s25047/s25047-2704-05-04-10-44"
    record = wfdb.read_record(
        path, layout="uniform", start=25735, stop=25750, force_channels=True
    )
    assert record.metadata.n_frames == 15
    assert [(s.name, s.start, s.stop) for s in record.source_segments] == [
        ("~", 0, 5),
        ("3234460_0001", 5, 15),
    ]

``read_segments`` keeps the segments apart, and returns a
``SegmentedRecordData``. Each entry has a ``name``, its position in the record
(``master_start`` and ``master_stop``), and its values in ``data``, or
``None`` for a gap. A segment can have no channels when it holds none of those
requested. ``channel_header`` is the header that defines the channels, and
``metadata`` describes the selection as a whole:

.. code-block:: python

    segments = wfdb.read_segments(path, layout="uniform", start=25735, stop=25750)
    assert segments.segments[0].data is None  # The five-frame gap
    assert segments.segments[1].name == "3234460_0001"

``segments.plot()`` plots every segment on one time axis, with the segment
boundaries marked and gaps shaded. ``with_segment(index, data)`` replaces the
values of a segment, and ``shift_time`` moves the start time of the record and
its segments together.

The three ways of listing segments count frames differently:

.. list-table::
   :header-rows: 1
   :widths: 28 30 42

   * - Segments
     - Frames
     - Entries
   * - ``read_header(path).segments``: ``SegmentReference``
     - Each entry gives its ``n_frames`` in the source record.
     - Every entry in the main header, including the layout segment and
       ``~`` gaps. No segment files are read.
   * - ``read_segments(path, layout="uniform").segments``: ``SegmentData``
     - Positions in the source record.
     - Gaps have ``data=None``. The layout segment is not an entry; it is
       ``channel_header``.
   * - ``read_record(path, layout="uniform").source_segments``:
       ``SourceSegment``
     - Positions in the record that was read, from 0.
     - Every segment that frames came from, including gaps. The layout
       segment is not an entry.

Writing
~~~~~~~

``write_segments(path, segments)``, or ``segments.write(path)``, writes a
``SegmentedRecordData`` as a new multi-segment record, keeping its segment
boundaries and gaps. The segments are named after the record, as
``record_0001`` and so on, and the record starts at frame 0. A segment with
none of the selected channels becomes a gap. Pass ``formats`` when a source
format cannot be written or the segments do not agree on one:

.. code-block:: python

    segments = wfdb.read_segments(
        "sample-data/multi-segment/fixed1/v102s", layout="uniform", stop=1000
    )
    segments.write("output/selected-segments")

To write a new multi-segment record from your own data, use
``SegmentedRecordWriter``. Add each segment with its start time, and the
writer fills the gaps between them with ``~`` segments. Each segment is
written as it is added, so only one needs to be in memory, and the layout and
main headers are written when the writer is closed. If an error ends the
``with`` block, nothing is written::

    with wfdb.SegmentedRecordWriter("record", fs=125, formats="16") as writer:
        for start, values, names, units in segments:
            writer.add(values, start=start, channel_names=names, units=units)

``add`` takes the same values and options as ``write_signals``, or a
``RecordData``. A signal sampled faster than the frame rate can be given with
``signal_fs``, which must be a whole multiple of the frame rate. ``frame_rate``
gives the highest frame rate that suits a set of sampling frequencies:
``wfdb.frame_rate([500, 250, 62.5])`` is 62.5. A signal's units and samples
per frame must be the same in every segment. In the layout segment, each
signal gets the largest ADC gain it has in any segment, so that readers that
convert every segment to the layout's gain lose no precision.

Splitting timestamped samples
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Data exported from monitoring systems often come as samples with timestamps.
``split_segments(times, fs=..., max_gap=..., max_duration=...)`` finds where
each segment of a multi-segment record should start and end. A gap in the
samples, a segment longer than ``max_duration``, or a change in
``channels_present`` starts a new segment. A gap up to ``max_gap`` can instead
be kept in its segment, and ``TimedSegment.fill`` puts missing samples in
it::

    segments = wfdb.split_segments(
        times, fs=125, max_duration=datetime.timedelta(hours=8),
    )
    for segment in segments:
        values = segment.fill(samples)  # one row per frame, NaN in any gaps

Finding gaps from timestamps alone is a heuristic. A jump in the timestamps
does not always mean that samples are missing: the clock may have been
adjusted, or the timestamps may not match when the samples were acquired. And
samples can be missing without a jump that is large enough to see. Frames are
counted from the interval between each sample and the next, so a clock that
runs slightly fast or slow does not build up an error, but a clock that is
adjusted looks like a gap, or like samples that go backwards, which is an
error.

Many sources also give a sequence number for each sample, such as a count of
ticks of the clock that acquired it. These are a more reliable measure of when
each sample occurred, and ``split_segments`` uses them when given as
``sequence``, with ``sequence_fs`` ticks per second. Frames are then counted
from the sequence numbers, a jump in the sequence numbers is a gap, and the
timestamps only give the record's start time::

    segments = wfdb.split_segments(
        times, fs=125, sequence=sequence_numbers, sequence_fs=1000,
    )

Callers that know from their source where a recording was interrupted can
also pass ``breaks``, one boolean per sample, with ``True`` where a new
segment must start. Breaks are applied alongside gaps, channel changes and
``max_duration``, and segments after a break start from the time, or sequence
number, of their first sample.

Each ``TimedSegment`` records why it starts in ``reason`` (``"start"``,
``"gap"``, ``"break"``, ``"channels"``, or ``"max_duration"``). For any
segment that follows a gap (regardless of ``reason``), ``gap_frames`` and
``gap_seconds`` give the size of the preceding gap, measured from the sequence
numbers if given or from the times otherwise, and are ``None`` when the
segment is the first or follows the previous one directly.

Where the source says which samples are missing or invalid, check the segments
against it too. ``split_segments`` and ``TimedSegment`` are provisional, so
their details may change in a minor release.


Reading Long Records in Chunks
------------------------------

``iter_dataframes`` reads a record in chunks, so that a long recording does
not have to fit in memory. Each chunk is a pandas DataFrame with one column per
channel and the time as its index. Headers are read once, including for
remote records:

.. code-block:: python

    for chunk in wfdb.iter_dataframes("sample-data/100", chunk_size=3600):
        print(chunk.shape)

The chunks are uniform: channels with several samples per frame are
averaged. ``iter_dataframes`` takes ``start``, ``stop``, ``kind``,
``signal_alignment`` and ``resolution``, as ``read_record`` does. With
``kind="digital"``, the columns are pandas nullable integers, with ``pd.NA``
for missing samples. Use ``read_record(..., layout="expanded")`` if every
sample is needed.


WFDB Annotations
----------------

``read_annotations`` reads an annotation file, or part of one, and returns an
``Annotation``. Pass the annotation filename, or the record and
``annotator=``:

.. code-block:: python

    annotation = wfdb.read_annotations("sample-data/100.atr", stop=3600)
    annotation.n_annotations  # 14
    annotation.sample_indices[:3]  # array([ 18,  77, 370])
    annotation.symbols[:3]  # ['+', 'N', 'N']

    annotation = wfdb.read_annotations("sample-data/100", annotator="atr")

``start`` and ``stop`` select the annotations by sample number.
``relative_samples=True`` counts their sample numbers from ``start``, as for a
record read from ``start``. ``label_fields`` chooses which label fields to
fill: ``"symbol"`` (the default), ``"label_store"`` and ``"description"``.

An ``Annotation`` holds one entry per annotation in ``sample_indices`` (the
position in the signal), ``symbols``, ``subtypes``, ``channels``, ``numbers``,
``notes``, ``label_codes`` and ``descriptions``, along with ``record_name``,
``extension`` (the annotator) and ``fs``.

To write annotations, make an ``Annotation`` and pass it to
``write_annotations``, or call its ``write`` method, with the annotation
filename. The sampling frequency is written to the file unless
``write_fs=False``:

.. code-block:: python

    beats = wfdb.Annotation(
        record_name="new_record",
        extension="atr",
        sample_indices=np.array([10, 260, 510]),
        symbols=["N", "N", "V"],
        fs=250,
    )
    wfdb.write_annotations("output/new_record.atr", beats)

``write_annotations`` cannot add a file to an existing ``.wfdb`` archive. To
store annotations in an archive, write them with the record (see `Annotations
with a record`_).

``merge_annotations(first, second)`` combines two annotations of the same
record and returns a new ``Annotation``. ``start`` and an exclusive ``stop``
select a range of samples. Annotations at the same sample keep their order,
and duplicates are kept. ``show_annotation_labels`` and
``show_annotation_classes`` show the standard annotation labels and classes.


Checking WFDB Records
---------------------

Run ``wfdb check PATH`` before sharing a record or a dataset directory. The
command accepts a local record, a remote record URI, a local or remote
``.wfdb`` archive, or a local dataset directory. It follows multi-segment
references, compares segment lengths, master channel counts, and fixed-layout
signals, verifies signal file references and the minimum size of uncompressed
signal files, and reads the first frame of each segment. It exits with status
1 if it finds a problem. It does not scan all samples or annotation files.
Remote dataset directories are not enumerated; pass a record or archive URI.

.. code-block:: shell

    wfdb check physionet://mitdb/1.0.0/100
    wfdb check https://example.org/records/100.wfdb

The same checks are available from Python:

.. code-block:: python

    for issue in wfdb.check_dataset("my-dataset"):
        print(issue.path, issue.code, issue.message)


Baseline and ADC Zero
---------------------

The WFDB specification defines the `baseline`_ as the sample value, in ADC
units, that corresponds to zero physical units, and the `ADC zero`_ as the
sample value the ADC would produce for an input in the middle of its range.
These values can differ. When reading physical samples, WFDB uses
``(digital_sample - baseline) / adc_gain``, even if ``adc_zero`` has another
value.

.. _baseline: https://github.com/wfdb/wfdb-spec/blob/v2.0.0/spec/model/signals.md#baseline
.. _ADC zero: https://github.com/wfdb/wfdb-spec/blob/v2.0.0/spec/model/signals.md#adc-zero

The `MIT-BIH Noise Stress Test Database
<https://physionet.org/content/nstdb/1.0.0/>`_ illustrates why this matters.
Record ``118e24`` has gain 200 adu/mV, baseline 1024, and ADC zero 0. Its
noise-free opening contains digital samples 1024 lower than those of the
source MIT-BIH Arrhythmia Database record ``118``, whose baseline and ADC zero
are both 1024. Applying each record's header calibration makes the physical
samples in ``118e24`` 5.12 mV lower than those in ``118`` over that interval.
WFDB Python follows the published headers here; replacing ``baseline`` with
``adc_zero`` would change the meaning of the stored calibration. See
`issue #752 <https://github.com/MIT-LCP/wfdb-python/issues/752>`_ for a
reproducible comparison with the WFDB C tools.


Source Locations
----------------

The readers take the source as their first argument, ``path``: a local record
stem, a ``.wfdb`` archive, a supported cloud or ``physionet://`` URI, or an
HTTP URL. ``read_record``, ``read_segments``, ``read_header`` and
``read_multi_segment_headers`` also accept a ``.hea`` filename.
``read_annotations`` takes an annotation filename (such as ``100.atr``), or a
record stem or archive with ``annotator="atr"``. ``read_edf``, ``rdedfann``
and ``read_wav`` take a file path or URI with its extension, and do not read
``.wfdb`` archives.

The writers also take a complete path: a record stem, cloud URI, or local
archive for ``write_record``, ``write_signals`` and ``write_segments``, and an
annotation filename for ``write_annotations``. ``physionet://`` and HTTP
destinations, and archives in cloud storage, are not supported.

A missing local file is never looked for on PhysioNet. To read a remote
record, pass its URI: see `Reading From PhysioNet`_ and `Reading From a Custom
HTTP Server`_.

To search local directories for a record, call ``find_record``:

.. code-block:: python

    path = wfdb.find_record("mitdb/100", search_path=["/data/physionet", "."])
    record = wfdb.read_record(path, layout="uniform")

The first directory that contains ``mitdb/100.hea`` or ``mitdb/100.wfdb`` is
used, and within one directory, the header takes precedence. The returned
path is absolute. The readers do not search directories themselves. If the
``WFDB`` environment variable lists only local directories, separated by the
operating system's path separator, pass ``search_path=wfdb.wfdb_search_path()``
to use it. This does not support the URLs, whitespace separators or indirect
path files of WFDB C.


.. _wfdb-archives:

WFDB Archives
-------------

A ``.wfdb`` archive is a ZIP file containing the files of a single record:
its header file, the signal files listed in the header, and optionally
annotation files. The files are at the top level of the archive, and the
header file is named after the archive (for example, ``100.wfdb`` contains
``100.hea``). Files are stored without compression, so that part of a signal
can be read without decompressing the whole file. Archives made by other tools
may compress their files, and can still be read.

To read a record from an archive, pass the path of the archive, including the
``.wfdb`` extension, to ``read_record``, ``read_segments`` or ``read_header``.
Annotations are read the same way with ``read_annotations``. To write a record
into an archive, pass the path of the archive to ``write_signals`` or
``write_record``, and pass any annotation files to write with it as
``annotations``.

.. code-block:: python

    # Write a record into an archive
    signal = wfdb.read_record("sample-data/100", layout="uniform").signals.values
    wfdb.write_signals("output/100.wfdb", signal[:, :1], fs=360,
                       kind="physical", formats="212", channel_names=["MLII"],
                       units=["mV"])

    # Read the record back, or part of it
    record = wfdb.read_record("output/100.wfdb", layout="uniform")
    record = wfdb.read_record("output/100.wfdb", layout="uniform",
                              start=1000, stop=2000)

    # Write a record and its annotations into one archive, and read the
    # annotations
    record = wfdb.read_record("sample-data/100", layout="uniform",
                              kind="digital")
    annotation = wfdb.read_annotations("sample-data/100", annotator="atr")
    wfdb.write_record("output/100.wfdb", record, annotations={"atr": annotation})
    annotation = wfdb.read_annotations("output/100.wfdb", annotator="atr")

An archive holds a single record, and its header file must be named after the
archive, so the archive's name is the record name with the ``.wfdb``
extension.

For a multi-segment record, the archive contains the main header together with
the header and signal files of each segment. ``write_segments`` writes them
all when the path ends in ``.wfdb``. It names the segments after the record,
as ``v102s_0001`` and so on. ``write_segments`` cannot yet write annotation
files. To put a multi-segment record and its annotations in one archive, write
them to a directory, then collect the files with ``create_archive``.

.. code-block:: python

    import glob

    from wfdb.io.archive import create_archive

    segments = wfdb.read_segments("sample-data/multi-segment/fixed1/v102s",
                                  layout="uniform")

    # Write the record and all its segments into v102s.wfdb
    wfdb.write_segments("output/v102s.wfdb", segments)

    # Or write the record and an annotation file, then archive them
    Path("output/v102s").mkdir(exist_ok=True)
    wfdb.write_segments("output/v102s/v102s", segments)
    wfdb.write_annotations("output/v102s/v102s.atr", annotation)
    create_archive(sorted(glob.glob("output/v102s/v102s*")), "output/v102s.wfdb")

    # Read the record as one combined record, or as its segments
    record = wfdb.read_record("output/v102s.wfdb", layout="uniform")
    segments = wfdb.read_segments("output/v102s.wfdb", layout="uniform")

    # Read the header of one segment
    header = wfdb.read_header("output/v102s.wfdb", segment="v102s_0001")

Archives can be read from local files, HTTP URLs, supported cloud storage, and
``physionet://`` URIs. Remote archives must support seeking; HTTP servers must
support byte-range requests. Creating an archive in cloud storage or on
PhysioNet is not supported.


.. _cloud-storage-access:

Cloud Storage Access
--------------------

WFDB Python reads and writes records and annotations in cloud storage through
the ``fsspec`` library. Pass a cloud URI as the path when reading or writing.

**Supported protocols:** ``s3://`` (Amazon S3), ``gs://`` (Google Cloud
Storage), ``az://`` (Azure Blob Storage), ``azureml://`` (Azure ML), and
``memory://`` (in-memory filesystems, useful for testing).

**Prerequisites:** Install the ``fsspec`` backend for your cloud provider
(``fsspec`` itself is installed with ``wfdb``):

.. code-block:: bash

    pip install s3fs      # Amazon S3
    pip install gcsfs     # Google Cloud Storage
    pip install adlfs     # Azure Blob Storage

**Usage examples:**

.. code-block:: python

    # Read a record from Amazon S3
    record = wfdb.read_record("s3://my-bucket/wfdb-data/100", layout="uniform")

    # Read from Google Cloud Storage
    record = wfdb.read_record("gs://my-bucket/wfdb-data/100", layout="uniform")

    # Read annotations from S3
    ann = wfdb.read_annotations("s3://my-bucket/wfdb-data/100", annotator="atr")

    # Write a record and its annotations to S3
    wfdb.write_record("s3://my-bucket/copies/100", record,
                      annotations={"atr": ann})

**Authentication:** Configure credentials through the standard
provider-specific mechanism (e.g., ``~/.aws/credentials`` for S3,
``GOOGLE_APPLICATION_CREDENTIALS`` for GCS). The ``fsspec`` library handles
credential discovery automatically.

Writing to cloud storage also works with ``write_signals``, ``write_segments``
and ``write_annotations``. The files are first written to a temporary local
directory, then uploaded, so a write needs enough local space for the complete
record. The main header is uploaded last, but replacing a record with multiple
files is not atomic: readers may see a mix of old and new files while an
upload is in progress. ``.wfdb`` archives in cloud storage cannot be written.


.. _reading-from-physionet:

Reading From PhysioNet
----------------------

Records and annotations on PhysioNet can be read with a ``physionet://`` URI,
using the ``physionet`` package (installed with the ``cloud`` extra, ``pip
install "wfdb[cloud]"``). The URI is the database, its version and the record
name, as in ``physionet://mitdb/1.0.0/100``. Use ``latest`` as the version to
read the newest one, and pin a version when the results must be reproducible.

.. code-block:: python

    record = wfdb.read_record(
        "physionet://mitdb/1.0.0/100", layout="uniform", stop=3600
    )
    ann = wfdb.read_annotations("physionet://mitdb/1.0.0/100.atr")

Files are read with HTTP range requests: open databases from the AWS open data
mirror, and restricted ones from PhysioNet. For signal files, only the parts
that hold the samples that are needed are read, so reading a few seconds of a
long recording does not download the whole file. Header and annotation files
are read in full (``read_annotations`` reads the whole annotation file, even
with ``stop``). Files that the ``physionet`` package has already downloaded
into its cache are read from there.

Restricted databases can be read once you have access to them on PhysioNet and
have signed in, by running ``physionet login`` once in a terminal (or setting
``PHYSIONET_TOKEN``). See the `physionet package
<https://github.com/MIT-LCP/physionet>`_ for details.

For records in subfolders, include the whole path in the URI, for example
``physionet://mimic-iv-ecg/1.0/files/p1000/p10000032/s40689238/40689238``.


.. _reading-from-custom-http-server:

Reading From a Custom HTTP Server
---------------------------------

Pass a complete HTTP or HTTPS URL as the path when a record is hosted outside
PhysioNet. The header, signal files, and annotations must be available at
their referenced paths on that server:

.. code-block:: python

    record = wfdb.read_record(
        "https://mirror.example.org/files/mitdb/1.0.0/100",
        layout="uniform", stop=3600
    )
    annotations = wfdb.read_annotations(
        "https://mirror.example.org/files/mitdb/1.0.0/100.atr"
    )

Reading HTTP URLs needs ``aiohttp``, which is installed with the ``cloud``
extra (``pip install "wfdb[cloud]"``).

HTTP reads use range requests for signal files, so the server must support
byte ranges to read part of a signal file efficiently. These URLs do not use
the ``physionet`` package's saved sign-in; use ``physionet://`` for restricted
PhysioNet records. HTTP URLs with query strings, such as signed URLs, work for
``.wfdb`` archives, because an archive is one file. They do not work for
records with separate header, signal and annotation files, which are found
beside the header.


Reading From Memory
-------------------

Records and annotations can also be read from the in-memory filesystem of
``fsspec``, for example when the files come from an upload form instead of
from disk. Store all files of the record in the same directory, and pass a
``memory://`` URI as the path:

.. code-block:: python

    import fsspec

    fs = fsspec.filesystem("memory")
    fs.pipe("/upload/100.hea", hea_bytes)
    fs.pipe("/upload/100.dat", dat_bytes)
    fs.pipe("/upload/100.atr", atr_bytes)

    record = wfdb.read_record("memory://upload/100", layout="uniform")
    ann = wfdb.read_annotations("memory://upload/100", annotator="atr")

The files stay in memory until they are removed, for example with
``fs.rm("/upload", recursive=True)``.

.. warning::

    The in-memory filesystem is shared by the whole process, and everything
    that opens a file shares a single file position. Use a unique directory
    for each upload, and do not read the same record from several threads at
    once, as this can return wrong data without raising an error.


Downloading
-----------

``download_records`` downloads the files of WFDB records listed in a
database's ``RECORDS`` file, and ``list_records`` lists the records, expanding
nested folders into record names. Both take a database slug, with an optional
subfolder, and a ``version``; without a version they use the latest one. For a
whole PhysioNet project, including PDFs, CSVs and other files, use
``physionet.download``.

``download_records`` downloads all records and no annotations by default. Pass
``annotators="all"`` to include every annotation file, or a list such as
``annotators=["atr"]`` to choose some. An empty ``records`` sequence downloads
nothing. It returns the paths of the files once the download is complete.
Listing every record of a deeply nested database can take many requests; the
folder listings run concurrently, at most eight at a time.

``list_databases()`` lists the databases published on PhysioNet, as
``physionet.api.PublishedProject`` objects with each database's ``slug``,
``version``, ``title`` and ``access_policy``. The list includes databases that
need credentials or an agreement to access, and databases without WFDB
records; only those with a ``RECORDS`` file work with ``list_records`` and
``download_records``. Pass ``all_versions=True`` to list every version.
