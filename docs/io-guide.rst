I/O Guide
=========

How to read, write, check and download WFDB records and annotations with the
``wfdb.io`` subpackage. Each function and class is described in full in the
:doc:`I/O API reference <io>`.


WFDB Records
------------

``read_record(path, layout="uniform")`` returns ``RecordData``: one selected
signal representation, fixed metadata, and editable signal arrays. The
``start`` and exclusive ``stop`` arguments select frames; ``kind`` chooses
physical or digital values. The required ``layout`` is ``"uniform"`` to
average multiple samples per frame or ``"expanded"`` to retain every sample.
Multi-segment records are combined. Use ``read_segments`` for uncombined
segments, or ``rdrecord`` for the mutable legacy ``Record`` or ``MultiRecord``.
Call ``record.plot(annotation=..., return_fig=True)`` to plot a ``RecordData``
directly. ``plot_wfdb`` also accepts it alongside legacy ``Record`` objects.
Masked digital samples appear as gaps in the plot.

When selecting channels by name, ``read_record`` raises
an error if any requested name is absent from the source header. Use
``missing_channels="ignore"`` to select only matching names. For a
variable-layout record, a name in the layout header is valid even if no
selected segment contains it; ``force_channels`` controls whether that
channel remains in the returned record. If no requested names match the
header, the reader raises an error even in ``"ignore"`` mode.
Duplicate channel selections and a bare string for ``channel_names`` are
also rejected with clear errors. ``rdrecord`` keeps its existing behavior
of skipping unknown names.
The newer reader does not accept ``warn_empty`` (which was available in
5.10.0); invalid or empty channel-name selections give clear errors instead.
It accepts lists, tuples, ranges, and one-dimensional NumPy arrays for
channel selection.

``Record`` and ``MultiRecord`` have a mutable ``signal_names`` alias for
``sig_name``. Their constructors accept either keyword and reject both when
each has a value. Reading or setting either name uses the same underlying
list, which is not copied. The older name remains available without warnings.
For a ``MultiRecord`` without ``sig_name``, ``signal_names`` is also ``None``;
the channel-defining header is available through ``source_signal_header``
after a signal read.

To inspect channel definitions without loading signal samples, call
``read_channel_header(path)``. It returns a ``SingleSegmentHeader`` for both
single- and multi-segment records, or ``None`` if every segment is a gap.
For variable layout it reads the layout header; for fixed layout it reads the
first non-gap segment header. Its file layout and calibration describe that
source header, so they may differ in later segments. On a loaded record,
``source_signal_header`` gives the complete header used for that read; for
fixed layout it may be a later segment's header. For example:

.. code-block:: python

    header = wfdb.read_channel_header("sample-data/multi-segment/041s/041s")
    if header is not None:
        for signal in header.signals:
            print(signal.name, signal.units, signal.samples_per_frame)

``n_signals`` is a mutable alias for ``n_sig`` on both record classes. It is
the declared number of channels in the current record view, including a
header-only record. It is not recalculated when an array or channel list is
edited. Update the count and per-channel fields together: ``Record`` writers
reject mismatches with the selected array, and ``MultiRecord.wrsamp`` checks
the master count against its fixed-layout segments or variable-layout header.
Each access to ``Record.metadata`` creates an immutable snapshot whose
``n_signals`` is derived from the current declared count. Both constructors
accept ``n_signals`` instead of ``n_sig`` and reject calls that supply values
for both. The new spelling accepts non-negative integers or ``None``; the
existing ``n_sig`` attribute retains its legacy assignment behavior.

``n_frames`` is a mutable alias for ``sig_len`` on both record classes. It
counts base sample frames in the current view, including frames in gaps of a
multi-segment record. An expanded channel can contain several samples per
frame, so its array length can exceed ``n_frames``. The alias does not change
when an array is edited. Both constructors accept ``n_frames`` instead of
``sig_len`` and reject calls that supply values for both. The new spelling
accepts non-negative integers or ``None``; direct ``sig_len`` assignment keeps
its legacy behavior. Each ``Record.metadata`` access snapshots the current
frame count.

``write_record`` and ``Record.write`` check a declared ``n_frames`` against
the selected array before writing. If it is ``None``, they derive it from the
array on a copy of the record.

``Record.formats`` is a mutable alias for the per-channel ``fmt`` list. It
describes the WFDB storage format in the signal files, not the shape or dtype
of an array returned by a read. Both names share one list, and the
``Record`` constructor accepts either keyword. The writer checks the chosen
formats when the record is saved. Assignments through ``formats`` accept
``None`` or a list of known WFDB format codes, including read-only formats
and ``"0"`` for null channels. Direct assignments through ``fmt`` keep their
legacy behavior. A ``MultiRecord`` has no top-level format list; its segment
records carry their own formats.

``Record.samples_per_frame`` is a mutable alias for the per-channel
``samps_per_frame`` list. Each entry gives the number of samples stored in one
base frame for that channel. In an expanded read, channel ``i`` therefore has
``n_frames * samples_per_frame[i]`` values. Both ``Record`` constructor names
refer to the same list; the new spelling accepts ``None`` or a list of
positive integers. A ``MultiRecord`` has no top-level samples-per-frame list:
its segment records carry their own lists. The immutable ``SignalHeader``
also exposes this field for each source signal.
On a uniform read, ``samples_per_frame`` can still describe the source file's
frame layout even though ``p_signal`` or ``d_signal`` contains one value per
channel per frame. A uniform write stores one sample per frame for each
channel; it leaves the original record's list unchanged. For the number of
values currently loaded, inspect the selected signal array. Expanded writes
check that every multiplier is positive, including after in-place list edits.

``Record`` also has readable names for its four loaded signal arrays:
``physical_signals`` and ``digital_signals`` are uniform 2D arrays, while
``expanded_physical_signals`` and ``expanded_digital_signals`` are lists of 1D
arrays with every channel sample. They refer to ``p_signal``, ``d_signal``,
``e_p_signal``, and ``e_d_signal``, respectively. Either spelling can be used
in the constructor or for assignment. Both spellings share the same object;
there is no extra copy or synchronization. Several forms can be present, and
editing one form does not update the others. ``Record.write`` requires a
``kind`` or ``layout`` choice when it cannot select a unique form. For an
explicit result containing exactly one form, use ``read_record``.
Assignments through the readable names check that uniform values are 2D
NumPy arrays and expanded values are per-channel 1D arrays. Physical arrays
must have a floating dtype and digital arrays an integer dtype. Expanded
values may be a list or tuple; a tuple is stored as a list of the same arrays
because the existing writer requires a list. Assignments through the older
names retain their existing behavior.

.. code-block:: python

    import wfdb

    record = wfdb.rdrecord("sample-data/100", sampto=10)
    assert record.signal_names == ["MLII", "V5"]
    record.signal_names[0] = "ECG"
    assert record.sig_name[0] == "ECG"

``write_record(path, record)`` writes the current values of a single-segment
``Record`` or ``RecordData`` to a destination stem or local ``.wfdb`` archive.
For a ``Record``, it writes a selected or flattened read as one record.
When a ``Record`` holds more than one signal form, use ``kind`` and ``layout``
to choose which one to write. The original object is unchanged.
``record.write(path, kind=..., layout=...)`` uses the same writer with the
record as its receiver.
Before writing, it checks that ``n_sig`` (when set), the selected signal array,
and retained per-channel header fields agree on the channel count. A mismatch
raises ``ValueError`` listing every mismatched field and suggests using
``rdrecord(..., channels=[...])`` for a mutable subset. ``byte_offset`` is cleared;
``init_value`` and ``checksum`` are regenerated from the selected values.
When several arrays are loaded, ``kind`` and ``layout`` select the one whose
channel count is checked. If ``n_sig`` is unset, the writer fills it on its
copy from that array.

For ``RecordData``, ``write_record(path, data)`` calls ``data.write(path)``.
Both accept ``signal_alignment`` and ``formats`` and produce the same files.
``kind`` and ``layout`` apply only to ``Record`` because ``RecordData``
already holds one signal form. ``formats`` applies only to ``RecordData``;
a mutable ``Record`` uses its ``fmt`` field.

``write_record``, ``Record.write``, ``RecordData.write`` and ``write_signals``
can write annotation files with the record. Pass ``annotations``, a mapping
of annotator names to ``Annotation`` objects. Each is written as a file named
after the record with the annotator as its extension, in the archive when the
path ends in ``.wfdb``, and next to the header file otherwise. This is the way
to store annotations in a ``.wfdb`` archive with these functions:
``write_annotations`` cannot add a file to an existing archive. Every
annotation is checked before any file is written, and an archive is only
saved if the record and all its annotations are written. Separate files are
written one at a time, so a failure while writing them can leave the record
without some of its annotations.

Annotation sample numbers must be relative to the start of the record that is
written. When writing a selection that does not start at the first frame,
read its annotations with ``relative_samples=True``. If every annotation lies
outside the written record, ``ValueError`` is raised; if only some do, a
warning is given.

.. code-block:: python

    record = wfdb.read_record("sample-data/100", stop=2000, layout="uniform")
    annotations = wfdb.read_annotations("sample-data/100.atr", stop=2000)
    record.write("copy.wfdb", annotations={"atr": annotations})

    # copy.wfdb contains copy.hea, copy.dat and copy.atr
    annotations = wfdb.read_annotations("copy.wfdb", annotator="atr")

``write_signals(path, values, ...)`` writes a new single-segment record from
arrays, without first constructing a ``Record``. It requires ``kind`` and
``formats`` explicitly. A 2D array is uniform; a sequence of 1D arrays is
expanded and requires ``samples_per_frame``. Physical values use ``NaN`` for
missing samples. Digital values use a NumPy masked array, or a plain integer
array with ``missing="none"`` to state that every value is valid. A caller
with a separate mask can make ``np.ma.array(values, mask=mask)``. The writer
requires nonempty, unique ``channel_names`` and one unit per channel.

.. code-block:: python

    import numpy as np
    import wfdb

    values = np.array([[0.0, 1.0], [0.5, np.nan], [1.0, 0.0]])
    wfdb.write_signals(
        "output/new_record", values, fs=250, kind="physical", formats="16",
        channel_names=["I", "II"], units=["mV", "mV"],
    )

For physical values, omit both ``adc_gain`` and ``baseline`` to calculate
them from the supplied data, or supply both explicitly. Separately written
chunks can have different calculated calibration. Digital values require
both. The output path can also be a writable cloud URI or local ``.wfdb``
archive. The function validates missing markers and format ranges before
creating files, returns ``None``, and leaves the input arrays unchanged.

.. code-block:: python

    record = wfdb.read_record(
        "sample-data/100", layout="uniform", start=100, stop=200,
        kind="digital",
    )
    assert record.signals.values.shape == (100, 2)

For a read/write round trip, pass the loaded ``RecordData`` to ``write_record``:

.. code-block:: python

    from pathlib import Path

    import numpy as np
    import wfdb

    Path("output").mkdir(exist_ok=True)
    original = wfdb.read_record(
        "sample-data/100", layout="uniform", kind="digital"
    )
    wfdb.write_record("output/100-copy", original)
    restored = wfdb.read_record(
        "output/100-copy", layout="uniform", kind="digital"
    )
    np.testing.assert_array_equal(restored.signals.values, original.signals.values)

This preserves the logical digital samples and record metadata needed for
the selected view, rather than promising identical file bytes or storage
layout. Physical values may change slightly when encoded and read again.
When any selected channel has nonzero skew, ``write_record`` and
``Record.write`` and ``RecordData.write`` require ``signal_alignment``. Use
``"aligned"`` when skew
was applied during reading or values were filtered or trimmed from that
aligned read. Use ``"raw"`` when the values still have the file's skew,
including a full read made with ``signal_alignment="raw"``:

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

``signal_alignment`` applies only to that write and does not shift samples.
The error explains both choices before creating any files. ``Record.wrsamp``
keeps its legacy behavior.
A valid option has no effect when the record has no skew.
A shortened raw view may still lack tail samples needed
to preserve source skew, and the writer rejects it before creating files. A
raw alignment option also cannot override changed source skew. After pickling,
the source selection is unavailable, so requesting raw alignment on a read record
is rejected; reread the source with ``signal_alignment="raw"`` instead.
The legacy ``rdsamp`` result is an array and a small fields dictionary;
passing that dictionary to ``wrsamp`` does not work directly because it
contains fields such as ``sig_len`` that ``wrsamp`` does not accept, and it
does not retain the source signal format. Use ``read_record`` and
``write_record`` when you want to write a loaded record.

``read_header`` returns a structured, immutable description of one WFDB header.
Its ``signals`` or ``segments`` entries describe the source file, while
``rdheader`` continues to return a mutable ``Record`` or ``MultiRecord``.
Header text is decoded as UTF-8 when valid, with a whole-file Latin-1
fallback for older headers. This rule applies to local, cloud, PhysioNet,
and ``.wfdb`` archive sources. New headers are written as UTF-8, so writing
a Latin-1 source converts its text encoding while retaining its characters.
When a legacy Latin-1 byte sequence also forms valid UTF-8, UTF-8 takes
precedence.
``n_frames`` counts base sample frames, and remains ``None`` when the header
omits the length. ``n_signals`` is the declared number of channels.
For a multi-segment record, ``read_header`` reads the main header only; each
``SegmentReference`` contains a name and length. To inspect a segment's
signal names, units, or calibration, pass its path to ``read_header`` in a
separate call. For a ``.wfdb`` archive, pass its local path or URI with
``segment=reference.name`` instead. Both approaches work for a
variable-layout record's zero-length layout segment. A ``~`` entry represents
a gap and has no header to read.
For recursive loading of segment headers, use ``rdheader(...,
rd_segments=True)``. ``read_header`` describes one physical header per call;
it does not replace that recursive API.

``read_multi_segment_headers`` is a metadata-only middle ground. It reads the
main multi-segment header and one channel-defining header: the zero-length
layout header for variable layout, or the first non-gap data segment header
for fixed layout. It returns both source headers and the segment reference in
an immutable ``MultiSegmentHeaderBundle`` object. It does not load samples or
the remaining segment headers. The second header's calibration describes that
segment, not necessarily all segments. ``read_header`` and ``rdheader`` keep
their existing behavior.

.. code-block:: python

    import wfdb

    headers = wfdb.read_multi_segment_headers(
        "sample-data/multi-segment/s25047/s25047-2704-05-04-10-44"
    )
    assert headers.main_header.layout == "variable"
    assert headers.signal_reference.name == "3234460_layout"
    print([signal.name for signal in headers.signal_header.signals])

.. code-block:: python

    import wfdb

    multi = wfdb.read_header("sample-data/multi-segment/041s/041s")
    assert isinstance(multi, wfdb.MultiSegmentHeader)
    first = wfdb.read_header(
        "sample-data/multi-segment/041s/" + multi.segments[0].name
    )
    assert isinstance(first, wfdb.SingleSegmentHeader)
    print(first.signals[0].name)

For a multi-segment archive, read the main header and a referenced segment
from the same archive:

.. code-block:: python

    multi = wfdb.read_header("041s.wfdb")
    assert isinstance(multi, wfdb.MultiSegmentHeader)
    first = wfdb.read_header("041s.wfdb", segment=multi.segments[0].name)
    assert isinstance(first, wfdb.SingleSegmentHeader)
    print(first.signals[0].name)

In a signal header, an omitted ``baseline`` is resolved to ``adc_zero`` if
present, or zero otherwise. Omitted optional fields such as ``adc_zero``,
``adc_res``, and ``init_value`` remain ``None`` so callers can distinguish
them from values explicitly stated in the file.

``Record.metadata`` returns a fresh, immutable snapshot of the current
logical record view. It reflects selected frames and channels and subsequent
edits to mutable ``Record`` attributes. Its channel entries contain names,
units, and calibration when those are defined for the returned view. The
``n_frames`` and ``n_signals`` counts come from the mutable ``sig_len`` and
``n_sig`` attributes; if an array is resized manually, update those attributes
too. ``signals`` is ``None`` while the channel count is unknown or invalid, or
logical channel attribute lists are inconsistent during an edit. The
``channels`` view groups each channel's logical and current storage fields.
It is ``None`` while any per-channel list is inconsistent or an integer storage
field contains a non-integer value, including a whole-number float. The
logical-only ``signals`` view can still be available in that case. Current
storage fields can differ from the source file and from a future write; use
``source_header`` for the source file's original header. The grouped storage
view omits ``skew`` because ``Record.skew`` may describe values that were
already aligned during reading. ``storage.samples_per_frame`` is the current
record declaration; a uniform loaded array has one value per frame even when
that declaration is greater than one.
``loaded_forms`` lists every array present, such as ``"physical_uniform"`` and
``"digital_uniform"`` when both are loaded, and is empty for a header-only
record. Sample counts per frame can differ across loaded forms, so inspect the
arrays for their actual shapes. This property is currently available on ``Record``,
including flattened multi-segment reads, but not on ``MultiRecord``.

.. code-block:: python

    record = wfdb.rdrecord("sample-data/100", sampfrom=100, sampto=200)
    metadata = record.metadata
    print(metadata.n_frames, metadata.signals[0].name)
    print(metadata.channels[0].storage.format)

``RecordData`` values from ``read_record`` and mutable records from
``rdrecord`` expose read-only ``source_header``,
``source_signal_header``, and ``source_selection`` views. ``source_header`` has the
same immutable type as ``read_header`` and describes the original file before
channel selection, range selection, or skew alignment. An omitted header
length remains ``None`` even when the loaded record has an inferred length.
For single-segment data, ``source_signal_header`` is the same header. For
multi-segment data, it is the channel-defining layout header or a non-gap
segment header already loaded by the read. ``source_selection.start`` and
``stop`` are base frame offsets in the source record; ``channels`` are
requested indices in ``source_signal_header.signals``, in requested order.
A variable-layout read
with ``force_channels=False`` may omit some requested channels from the
returned view. If none remain, ``read_record`` raises ``ValueError``. For a
multi-segment read, frame offsets refer to the main
source header. A segment within a preserved ``MultiRecord`` has its own source
views when loaded.

For ``Record`` and ``MultiRecord``, these views are ``None`` when built in
memory, returned by ``rdheader``, or restored from pickle. A pickled
``RecordData`` retains its source views. Copies retain them. They describe the
read operation and do not change when mutable ``Record`` fields are edited.
``Record.metadata`` describes the current logical view instead. For combined
multi-segment data, ``source_segments`` uses returned-frame offsets, while
``source_selection`` uses source-frame offsets.

Legacy records with multiple signal arrays
------------------------------------------

A mutable ``Record`` can hold physical and digital arrays at the same time.
The arrays are independent: editing one does not update the other.
``to_dataframe()`` uses the first available array in this order:
``p_signal``, ``d_signal``, ``e_p_signal``, ``e_d_signal``. Expanded arrays
must have equal lengths to form a DataFrame. A record with different samples
per frame across channels, such as ``mixedsignals``, cannot form a DataFrame
from its expanded arrays.

``wrsamp(expanded=False)`` writes ``d_signal`` when present, otherwise it
converts ``p_signal`` for writing. ``wrsamp(expanded=True)`` similarly uses
``e_d_signal`` before ``e_p_signal``. The ``expanded`` argument selects which
pair of arrays to use; it does not synchronize them.

The selected array must agree with ``n_sig`` and retained per-channel header
fields. If you slice its channels, select the same channels while reading or
update the metadata before calling ``wrsamp``. A mismatch raises ``ValueError``
before any files are written.
The legacy ``wrsamp`` method also requires ``n_sig`` to be set; ``write_record``
can infer it from the selected array.

If you edit physical values after loading a digital array, refresh the digital
array before writing:

.. code-block:: python

    from pathlib import Path

    Path("output").mkdir(exist_ok=True)
    record = wfdb.rdrecord("sample-data/100", sampto=10)
    record.d_signal = record.adc()
    record.p_signal[0, 0] = 0.0
    record.set_d_features(do_adc=True)
    record.wrsamp(write_dir="output")

For expanded data, call ``set_d_features(do_adc=True, expanded=True)`` and
``wrsamp(expanded=True)``. ``read_record`` returns one form at a time
and its conversions return independent arrays.

For a flattened multi-segment record, writing may change incompatible signal
file formats to format 32. An existing digital array is recoded to that format
while keeping its calibration, so the same digital values remain the source
of the written data.

Explicit signal values
----------------------

``read_record`` returns a ``RecordData`` with values, metadata, and source
segment provenance.
Legacy ``rdsamp`` continues to return a two-dimensional array and a fields
dictionary. The returned ``signals`` field is either
``UniformSignals`` (a two-dimensional array with one value per channel per
base frame) or ``ExpandedSignals`` (one array per channel, retaining every
sample). The ``layout`` argument is required: choose ``"uniform"`` to average
multi-frequency channels to one value per frame, or ``"expanded"`` to retain
every sample. Choose ``kind="physical"`` for floating values or
``kind="digital"`` for integer values. With expanded data, channel
``i`` has ``n_frames * samples_per_frame[i]`` values and a sample frequency
of ``metadata.fs * samples_per_frame[i]``. The metadata describes the selected
view, not necessarily the whole source header.
The expanded arrays on a mutable ``Record`` are lists; ``read_record`` returns
a tuple of arrays within ``ExpandedSignals``.

Physical values use ``NaN`` for missing samples. Digital ``read_record``
values are NumPy masked arrays: one 2D array for uniform layout, or one 1D
array per channel for expanded layout. A missing sample has a true mask entry;
the underlying integer at that position is not a valid sample. With no gaps,
``values.mask is np.ma.nomask``. Assigning a value to a masked position clears
its mask. Legacy ``rdrecord`` still returns integer marker
values in their digital arrays.

.. code-block:: python

    import numpy as np
    import wfdb

    read = wfdb.read_record("sample-data/100", layout="uniform", kind="digital")
    values = read.signals.values
    missing = np.ma.getmaskarray(values)
    valid = values.compressed()

Use ``np.ma.getmaskarray(values)`` to find gaps rather than comparing values
with a format-specific marker such as ``-32768``. ``np.asarray(values)`` and
``values.data`` discard the mask; many SciPy functions do the same. Handle
gaps explicitly before filtering or converting to a plain array. For
expanded data, inspect each channel's mask separately.

The result shape depends on ``layout``, not the number of selected channels.
Even with one channel, expanded values remain a tuple containing one 1D array,
and uniform values remain a 2D array with one column. To obtain a single
channel's 1D values:

.. code-block:: python

    expanded = wfdb.read_record(
        "sample-data/mixedsignals", channels=[0], layout="expanded"
    )
    channel = expanded.signals.values[0]

    uniform = wfdb.read_record(
        "sample-data/mixedsignals", channels=[0], layout="uniform"
    )
    channel = uniform.signals.values[:, 0]

The legacy read options map to the new reader as follows:

.. list-table:: Legacy and explicit signal read options
   :header-rows: 1
   :widths: 36 28 36

   * - ``rdrecord`` or ``rdsamp``
     - ``read_record``
     - Notes
   * - ``smooth_frames=True`` or ``False`` on ``rdrecord``
     - ``layout="uniform"`` or ``"expanded"``
     - ``rdsamp`` always returns uniform values.
   * - ``physical=True`` or ``False`` on ``rdrecord``
     - ``kind="physical"`` or ``"digital"``
     - ``rdsamp`` always returns physical values.
   * - ``return_res=N``
     - ``resolution=N``
     - The value selects numeric width in bits.
   * - ``sampfrom`` and ``sampto``
     - ``start`` and ``stop``
     - ``stop`` is exclusive, as ``sampto`` is.
   * - ``m2s=True`` on ``rdrecord``
     - Automatic
     - ``read_record`` always combines segments.
   * - ``m2s=False`` on ``rdrecord``
     - ``read_segments``
     - Use ``read_segments`` for an immutable segment view, or
       ``rdrecord(..., m2s=False)`` for a mutable ``MultiRecord``.

``read_record`` always returns a ``RecordData``; unlike ``rdsamp``, it does
not return an ``(array, fields)`` pair. ``rdrecord`` remains available when
a mutable ``Record`` or ``MultiRecord`` is needed.
``channels`` and ``channel_names`` keep their names. For a raw read, pass
``signal_alignment="raw"`` to ``read_record``; the default
is ``"aligned"``. The legacy ``rdrecord`` keeps ``ignore_skew``.

Conversions return a new result with independent arrays, even when the values
already have the requested kind. They preserve the layout and leave the
original values alone. An unmasked digital value equal to a format's missing
marker converts to a numeric physical value; only masked positions become
``NaN``. A legacy ``Record`` cannot keep that distinction. The signal arrays
remain mutable. ``resolution`` selects
the number of bits in the result, and accepts 8, 16, 32, or 64 for digital data
and 16, 32, or 64 for physical data. ``to_legacy_record`` provides
an independent ``Record`` for the existing writing API by copying all signal
values, which can be expensive for a large record. This API does not
change how ``rdrecord`` returns its four legacy signal fields, or the WFDB
files that either reader accepts.

.. code-block:: python

    read = wfdb.read_record(
        "sample-data/mixedsignals", kind="digital", layout="expanded"
    )
    print(read.signals.samples_per_frame)
    physical = read.to_physical()
    assert physical.signals.kind == "physical"

Editing a selected record
-------------------------

``RecordData.select(start=..., stop=..., channels=...)`` selects from the
current loaded arrays, including any sample edits already made. Frame bounds
and channel indices refer to the current view; ``channel_names`` can be used
instead of indices when each name identifies one channel. The result copies
the selected arrays and masks, and its ``source_selection`` still refers to
the original source record. Flattened ``source_segments`` are clipped and
rebased to the new view. The master ``source_header`` remains unchanged; for
fixed-layout data, ``source_signal_header`` follows the first retained data
segment, as it does on a direct read of that window.

``RecordData.with_values(values)`` replaces the current arrays while keeping
their kind, layout, frame count, channel count, and calibration. Physical
replacement arrays must contain floating values, using NaN for missing
samples. Digital replacement arrays must be NumPy masked integer arrays;
for a plain integer array with no missing samples, pass ``missing="none"``.
Known digital channel formats are checked for out-of-range and unmasked
missing-marker values when ``with_values`` is called. Channels assembled
from different source formats need a target ``formats=`` choice when written.
Both methods return independent arrays. ``select`` recomputes initial values
and checksums when the selected data has enough calibration information;
flattened physical multi-segment reads retain absent checksum declarations.
``with_values`` clears them. A source header can hold a signed checksum while
recalculation uses the equivalent unsigned value modulo 65536, so a full-record
selection can differ numerically from its source header. Writing either result
derives these fields from the values being saved. The source views identify
where the data came from;
they do not assert that edited samples still match the source file.

``RecordData.with_channels(names=..., units=...)`` corrects the loaded view's
channel labels. Supply a complete sequence for each field being changed.
Names must be unique when supplied; they may contain internal spaces. WFDB's
signal description is the channel name, so there is no separate description
field. ``RecordData.with_comments([...])`` replaces the record comments.
These methods accept printable Unicode text. Comments can begin or end with
spaces or ``#``; the header reader removes the initial ``#`` and one optional
space, then preserves the rest. They validate supplied
text immediately and return independent arrays. They update the selected view and leave
``source_header`` unchanged.
Changing a unit label does not rescale the samples or change gain and
baseline; use it to correct a mislabeled header, not to convert units.

For digital values, ``RecordData.with_calibration(adc_gain=..., baseline=...,
mode=...)`` changes the per-channel calibration. Both sequences must have one
value per loaded channel. Gains must be positive and finite, and baselines
must be signed 32-bit integers. ``mode="reinterpret"`` keeps the integers and
changes the physical values they represent. ``mode="rescale"`` changes the
integers to preserve the physical values as closely as the new calibration
allows. Rescaling requires a known current gain and baseline for each channel.
It uses the existing ADC rule: round to the nearest integer, with exact ties
going to the even integer. Values that hit a known format's missing marker or
exceed its valid range fail at the edit. Rescaling also preserves the loaded
integer dtype and rejects values that would require widening it. Both modes
copy the arrays and masks, and leave the source header unchanged. For physical
values, choose calibration when writing rather than editing the loaded values.

``RecordData.shift_time(timedelta(...))`` changes the selected start date and
time without changing samples. A time-only value wraps within the day, so
whole-day shifts have no visible effect without a date. A date-only value
accepts whole-day shifts and gains a midnight time because WFDB headers
cannot write a date without a time. The result has independent arrays, and
``source_header`` still contains the original timestamp. A written record
uses the shifted timestamp; the in-memory result still exposes the original
through provenance. Comments, annotations, and counter fields are unchanged.
For de-identification, review comments separately with ``with_comments`` and
do not share the result's source provenance if it is sensitive.

.. code-block:: python

    read = wfdb.read_record("sample-data/100", layout="uniform")
    selected = read.select(start=100, stop=200, channels=[1, 0])
    edited = selected.with_values(selected.signals.values * 2)
    labeled = edited.with_channels(names=["ECG lead V5", "ECG lead II"])
    labeled = labeled.with_comments(["Reviewed for release"])

    digital = wfdb.read_record("sample-data/100", kind="digital", layout="uniform")
    corrected = digital.with_calibration(
        adc_gain=[200.0, 200.0], baseline=[1024, 1024], mode="reinterpret"
    )

Writing a selected signal view
------------------------------

``RecordData.write(path)`` writes the selected frames, channels, and current
signal values to a new record stem or local ``.wfdb`` archive. It has the same
options and output as ``write_record(path, data)`` for that ``RecordData``.
It accepts the same writable cloud destinations as ``Record.wrsamp`` for
separate WFDB files; cloud ``.wfdb`` archives and ``physionet://`` writes are
unsupported. The local parent directory must already exist. The destination
basename becomes the new record name. Signal files are renamed while keeping
their channel grouping. Source byte offsets are dropped because the new files
do not need the original padding. The source ``RecordData`` is unchanged.

The round-trip promise is about the logical data. A digital read written in
the same format retains its sample values. Physical values are subject to
encoding precision, and a format change may recode digital missing-value
markers while preserving their masked positions. Frame count, channel names,
sample frequency, and starting date and
time come from the selected view. Missing or incompatible channel metadata
may be normalized by the existing writer. The writer does not promise the
same file bytes or source file layout. Flattened multi-segment data becomes
one record. If any selected channel has nonzero skew, pass
``signal_alignment="aligned"`` for an aligned read or transformed aligned
values, or ``signal_alignment="raw"`` for values retaining file skew (as
from a raw read). The arrays inside ``RecordData`` remain mutable,
so the writer cannot infer their current alignment from the original read.
The supported writable signal formats are those of ``Record.wrsamp``: 80,
212, 16, 24, 32, 508, 516, and 524. Other formats and invalid channel
groupings fail through the existing writer. Encoding can allocate converted
arrays, so large writes may use substantial memory.

Every ``RecordData`` write derives the output header's initial values and
checksums from the samples actually encoded. They can differ from the source
header after skew alignment, frame smoothing, or a channel selection.
Derived checksums use WFDB's signed 16-bit form.

For physical values, pass ``adc_gain`` and ``baseline`` together to control
the conversion to stored integers. Each must contain one value per selected
channel. Gains must be positive and finite; baselines must be signed 32-bit
integers. The options apply only to the new file and do not change the loaded
arrays or source metadata. When a flattened read has no unambiguous format
for a channel, pass ``formats`` as well. The writer checks the calibrated
values against each format's range and missing marker before creating files.
It recalculates initial values and checksums when calibration changes or a
format change recodes missing samples. Digital ``RecordData`` uses
``with_calibration`` to change its
calibration; mutable ``Record`` objects use their existing fields.

For digital writes, the writer infers each selected channel's target format
only when its loaded source segments agree. Pass ``formats="16"`` for all
channels or ``formats=["16", "212"]`` to choose per channel when source
formats differ or a channel is absent from the loaded segments. An unmasked
value equal to the target format's missing marker, or outside its valid range,
raises an error before any file is created. Filling a masked sample before
writing makes it a valid value.

.. code-block:: python

    from pathlib import Path

    Path("output").mkdir(exist_ok=True)
    selected = wfdb.read_record(
        "sample-data/100", layout="uniform", kind="digital", start=100, stop=200
    )
    selected.write("output/selected")
    restored = wfdb.read_record(
        "output/selected", layout="uniform", kind="digital"
    )
    assert (restored.signals.values == selected.signals.values).all()

Multi-segment reads
-------------------

``read_record`` combines a multi-segment recording into one continuous
``RecordData``. Its signal arrays contain the selected frames in time order.
``read_segments`` preserves the source boundaries in a
``SegmentedRecordData``. The legacy ``rdrecord(..., m2s=False)`` returns a
mutable ``MultiRecord`` with a ``segments`` list. In a variable-layout
record, the zero-length first segment describes the channel layout and
contains no samples.

The three segment descriptors answer different questions:

.. list-table::
   :header-rows: 1
   :widths: 28 30 42

   * - Descriptor
     - Coordinates
     - Entries
   * - ``read_header(path).segments``: ``SegmentReference``
     - Full source record; each entry gives its declared ``n_frames``.
     - Every reference in the main header, including the zero-length layout
       entry and ``"~"`` gaps. No segment files are read.
   * - ``read_segments(path, layout="uniform").segments``:
       ``SegmentData``
     - Selected result in absolute master-record frames.
     - Gaps have ``data=None``; real segments carry ``RecordData``. The
       zero-length layout entry stays on the container as ``channel_header``.
   * - ``read_record(path, layout="uniform").source_segments``: ``SourceSegment``
     - Combined result; ``start`` and exclusive ``stop`` begin at zero.
     - Every segment contributing frames, including gaps and data segments
       with no selected channel values. Zero-length layout entries are absent.

For either modern form, ``source_selection.start`` and ``.stop`` retain the
requested frame range in the *source* record. This lets you relate a selected
view back to the unselected header. A layout entry defines channels but
contributes no frames; a gap contributes frames but has no signal file. A
data segment can have a zero-channel ``RecordData`` when it has none of the
requested channels, without becoming a gap.

To inspect channel names and calibration without loading samples, use
``read_channel_header(path)``. It works for single- and multi-segment records
and returns the channel-defining header. If you also need the multi-segment
master header and its references, use ``read_multi_segment_headers(path)``.
For variable layout, the channel-defining header is the layout header; for
fixed layout, it is the first non-gap segment header. Other segments can
have different calibration; inspect their headers separately when those
details matter.

Use ``read_record`` when only the selected signal values and metadata are
needed. It returns a ``RecordData`` for either a single-segment source or a
combined multi-segment source; the latter retains ``source_segments`` for
provenance. A preserved segment sequence is available through
``read_segments(path, layout="uniform")``.

``read_segments`` reads the selected window eagerly and returns a
``SegmentedRecordData``. Its ``source_header`` is the master header, and
``channel_header`` is the variable-layout header or the first non-gap fixed
segment header. Its ``metadata`` describes the selected master view, including
the selected start time and channels, separately from the source headers.
Each entry has a name and ``master_start``/``master_stop``:
absolute, clipped master-record frame positions. In contrast,
``RecordData.source_segments`` uses offsets in the returned combined view.
A ``~`` gap has ``data=None``. A real entry contains a ``RecordData``
with the segment's own source header and only the requested channels present
there. A real entry can therefore have zero channels. The layout header is
never an entry, and selected channels are not padded across segments. A
segment with values can be written on its own with ``data.write(path)``;
writing a zero-channel entry raises ``ValueError``.
``with_segment(index, data)`` replaces a real segment after checking its
frame count, signal kind and layout, sampling frequency, and channel mapping.
``shift_time(delta)`` moves the selected master start and stated segment
times together, while keeping source headers as provenance.
Call ``segments.plot()`` to show all loaded entries on one master-record
timeline, with segment boundaries marked and gaps shaded.
Use ``write_segments(path, segments)`` or ``segments.write(path)`` to write the
selected view as a new multi-segment record. The output starts at frame zero
and uses generated segment names such as ``record_0001``. The writer preserves
boundaries and ``~`` gaps; a real segment with no selected channels becomes a
``~`` gap of the same length. The selected master metadata supplies the output
start time, while source headers remain provenance. This writer accepts local
record stems, supported writable cloud URIs, and local ``.wfdb`` archives.
It stages every file before replacing a local destination. Segment and layout
headers take their start times, including dates, from the selected master.
Pass ``formats="16"`` for every channel, or one format per selected channel in
master order, when a source format cannot be written or loaded segments do not
establish one format; each segment receives its own channels' formats. A
fixed-layout selection containing only ``~`` gaps is rejected because no data
segment would define its channels.

For example, write a selected window while keeping its segment boundaries::

    segments = wfdb.read_segments(
        "path/to/multi-segment-record", layout="uniform", start=0, stop=1000
    )
    segments.write("selected-segments")

To write a new multi-segment record from your own data, use
``SegmentedRecordWriter``. Add each segment with its start time, and the writer
fills every gap with a ``~`` segment, so that each segment is read at its own
time. Each segment is written as it is added, so only one segment needs to be
in memory. When the writer is closed, it writes the layout and master headers.
If an error ends the ``with`` block, nothing is written::

    with wfdb.SegmentedRecordWriter("record", fs=125, formats="16") as writer:
        for start, values, names, units in segments:
            writer.add(values, start=start, channel_names=names, units=units)

``add`` takes the same values and options as ``write_signals``, or a
``RecordData``. A signal sampled faster than the record's frame rate can be
given with ``signal_fs``, which must be a whole multiple of the frame rate.
``frame_rate`` gives the highest frame rate that suits a set of sampling
frequencies: ``wfdb.frame_rate([500, 250, 62.5])`` is 62.5. A signal's units and samples per frame must be the same in every segment. In the
layout segment, each signal gets the largest ADC gain it has in any segment,
so that readers that convert every segment to the layout's gain lose no
precision.

Data exported from monitoring systems often come as samples with timestamps.
``split_segments(times, fs=..., max_gap=..., max_duration=...)`` finds where
each segment of a multi-segment record should start and end. A gap in the
samples, a segment longer than ``max_duration``, or a change in
``channels_present`` starts a new segment. A gap up to ``max_gap`` can
instead be kept in its segment, and ``TimedSegment.fill`` puts missing
samples in it::

    segments = wfdb.split_segments(
        times, fs=125, max_duration=datetime.timedelta(hours=8),
    )
    for segment in segments:
        values = segment.fill(samples)  # one row per frame, NaN in any gaps

Finding gaps from timestamps alone is a heuristic. A jump in the timestamps
does not always mean that samples are missing: the clock may have been
adjusted, or the timestamps may not match when the samples were acquired.
And samples can be missing without a jump that is large enough to see. Frames
are counted from the interval between each sample and the next, so a clock
that runs slightly fast or slow does not build up an error, but a clock that
is adjusted looks like a gap, or like samples that go backwards, which is an
error.

Many sources also give a sequence number for each sample, such as a count of
ticks of the clock that acquired it. These are a more reliable measure of
when each sample occurred, and ``split_segments`` uses them when given as
``sequence``, with ``sequence_fs`` ticks per second. Frames are then counted
from the sequence numbers, a jump in the sequence numbers is a gap, and the
timestamps only give the record's start time::

    segments = wfdb.split_segments(
        times, fs=125, sequence=sequence_numbers, sequence_fs=1000,
    )

Callers that know from their source where a recording was interrupted can
also pass ``breaks``, one boolean per sample, with ``True`` where a new
segment must start. Breaks are applied alongside gaps, channel changes and
``max_duration``, and segments after a break start from the time, or
sequence number, of their first sample.

Each ``TimedSegment`` records why it starts in ``reason`` (``"start"``,
``"gap"``, ``"break"``, ``"channels"``, or ``"max_duration"``). For any segment
that follows a gap (regardless of ``reason``), ``gap_frames`` and ``gap_seconds``
give the size of the preceding gap, measured from the sequence numbers if given
or from the times otherwise, and are ``None`` when the segment is the first or
follows the previous one directly.

Where the source says which samples are missing or invalid, check the
segments against it too.

``split_segments`` and ``TimedSegment`` are provisional, so their details may
change in a minor release.

``MultiRecord.segment_views`` is a read-only snapshot derived from the current
``seg_name`` and ``seg_len`` lists. Each descriptor also has an ``index``,
``kind``, and ``n_frames``. The property returns ``None`` if the segment lists
are incomplete while a manually constructed record is being edited; check
for ``None`` before iterating in that case. It does not read any files. On a
header-only result from ``rdheader``, its offsets describe the full source
because no frame selection was made.

Each ``SourceSegment`` also has ``kind`` (``"gap"`` or ``"data"``) and
``n_frames``. An ordinary single-segment ``Record`` has
``source_segments=None``. Combining changes the in-memory view; it does not
rewrite or join the source files.

For variable-layout recordings, combining aligns channels by name. It fills
gaps and intervals where a channel is absent with missing values (``NaN`` in
physical arrays, a digital missing marker in digital arrays). By default,
channels absent from every selected segment may be omitted. Set
``force_channels=True`` to retain requested channels even when the selected
segments have no samples for them.

.. code-block:: python

    import wfdb

    path = "sample-data/multi-segment/s25047/s25047-2704-05-04-10-44"
    record = wfdb.read_record(
        path, layout="uniform", start=25735, stop=25750, force_channels=True
    )
    assert record.metadata.n_frames == 15
    assert [(s.name, s.start, s.stop) for s in record.source_segments] == [
        ("~", 0, 5),
        ("3234460_0001", 5, 15),
    ]

    segments = wfdb.read_segments(
        path, layout="uniform", start=25735, stop=25750
    )
    assert isinstance(segments, wfdb.SegmentedRecordData)
    assert segments.segments[0].data is None  # The five-frame gap.
    assert segments.segments[1].name == "3234460_0001"

``read_header`` returns the multi-segment header's references without loading
segment samples. Use it when only the source layout is needed.

Use ``iter_dataframes`` to process long recordings without loading the whole
signal into memory. Each chunk is a pandas DataFrame with the same columns
and absolute time index as a full-record DataFrame. Record and segment
headers are reused within one iterator, including for remote records:

.. code-block:: python

    import wfdb

    for chunk in wfdb.iter_dataframes(
        "physionet://mitdb/1.0.0/100", chunk_size=3600
    ):
        print(chunk.shape)

``iter_dataframes`` yields uniform tables and averages channels that have
multiple samples per frame. It accepts ``start``, ``stop``, ``kind``,
``signal_alignment``, and ``resolution``, like the newer record reader.
With ``kind="digital"``, columns use pandas nullable integers and gaps appear
as ``pd.NA``. The iterator identifies them using each source segment's format,
including when a chunk crosses a segment boundary.
``Record.to_dataframe()`` retains its existing integer columns and marker
values for digital records.
Use ``read_record(..., layout="expanded")`` if every sample is needed.
For code using the previous chunked-reader signature, replace ``sampfrom``
and ``sampto`` with ``start`` and ``stop``, ``physical=False`` with
``kind="digital"``, ``ignore_skew=True`` with
``signal_alignment="raw"``, and ``return_res`` with ``resolution``.
Replace ``pn_dir`` with a complete ``physionet://`` URI.


Checking WFDB records
---------------------

Run ``wfdb check PATH`` before sharing a record or a dataset directory. The
command accepts a local record, a remote record URI, a local or remote
``.wfdb`` archive, or a local dataset directory. It follows multi-segment
references, compares segment lengths, master channel counts, and fixed-layout
signals, verifies signal
file references and the minimum size of uncompressed signal files, and reads
the first frame of each segment. It exits with status 1 if it finds a problem.
It does not scan all samples or annotation files.
Remote dataset directories are not enumerated; pass a record or archive URI.

.. code-block:: shell

    wfdb check physionet://mitdb/1.0.0/100
    wfdb check https://example.org/records/100.wfdb

The same checks are available from Python:

.. code-block:: python

    import wfdb

    for issue in wfdb.check_dataset("my-dataset"):
        print(issue.path, issue.code, issue.message)

Baseline and ADC zero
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
WFDB-Python follows the published headers here; replacing ``baseline`` with
``adc_zero`` would change the meaning of the stored calibration. See
`issue #752 <https://github.com/MIT-LCP/wfdb-python/issues/752>`_ for a
reproducible comparison with the WFDB C tools.

Physical units and format ranges
--------------------------------

When writing a record, digital values must fit the chosen WFDB format.
``write_signals`` and ``write_record`` convert physical values with
``round(physical * adc_gain + baseline)``, and raise ``ValueError`` if any
falls outside the format's range. They do not clip or wrap. Without
``adc_gain`` and ``baseline``, ``write_signals`` chooses a gain and baseline
for each channel that fit its values into the format.

Format 212 stores 12-bit two's-complement values, but digital -2048 is its
missing-sample marker, so the writers also raise ``ValueError`` for a value
that lands on -2048. Write missing samples as NaN instead (or as masked
values for ``kind="digital"``). The usable signal range is therefore -2047
to 2047. At gain 200 adu/mV and baseline 1024 that is -15.355 mV to
+5.115 mV.

.. code-block:: python

    import numpy as np
    import wfdb

    # -16 mV is below the range of format 212 at this gain and baseline
    wfdb.write_signals("out", np.array([[0.0], [-16.0]]), fs=360,
                       kind="physical", formats="212", channel_names=["II"],
                       units=["mV"], adc_gain=[200], baseline=[1024])
    # ValueError: physical channel 0 exceeds format 212's valid range
    # -2047 to 2047 after calibration

Some PhysioNet databases, including the MIT-BIH Arrhythmia Database, were
digitized with an 11-bit ADC at gain 200 and baseline 1024, so their stored
samples lie in 0 to 2047 (-5.12 mV to +5.115 mV). That ADC range is
narrower than what format 212 can store at the same gain and baseline, so
values below -5.12 mV still write and read back correctly.

As an example of data that does not fit, in the St Petersburg INCART
12-lead Arrhythmia Database (version 1.0.0, 75 records, lead II only, no
missing samples), converting to gain 200 and baseline 1024 puts 2,153,612
of 34,695,000 samples (6.21%) outside format 212's storage range, and a
further 27 samples land exactly on -2048, so ``write_signals`` would raise.
Choose a format and gain that cover the physical range, let
``write_signals`` choose them, or requantize explicitly, and count how many
samples would not fit before writing.

The legacy ``wrsamp`` behaves differently: ``Record.adc`` does not clip, and
``wrsamp`` raises ``IndexError`` for values outside the format's storage
range (for format 212, -2048 to 2047), without a warning. It accepts digital
-2048, which ``rdrecord`` then reads back as NaN.

The INCART documentation says gains vary from 250 to 1100 adu/mV. The
``.hea`` files actually use 240 to 1063 adu/mV (seven records have gain 240
or 248). Always read the gain from the header.

WFDB Annotations
----------------

``Annotation`` has readable aliases for its per-annotation fields:
``sample_indices`` (``sample``), ``symbols`` (``symbol``), ``subtypes``
(``subtype``), ``channels`` (``chan``), ``numbers`` (``num``), ``notes``
(``aux_note``), ``label_codes`` (``label_store``), and ``descriptions``
(``description``). ``n_annotations`` is a read-only count computed from
``sample_indices``; the existing ``ann_len`` field retains its behavior.
``sample_indices`` gives positions in a signal, not signal values. The
constructor accepts either spelling for each field, but rejects values
supplied under both spellings. Each pair refers to one stored value, including
after reading or editing an annotation. Assignments through the new names
are checked against the annotation field rules; assignments through the
existing names keep their behavior.

``show_annotation_labels`` and ``show_annotation_classes`` are the readable
names for ``show_ann_labels`` and ``show_ann_classes``. Both sets of names
work without warnings.

``merge_annotations(first, second)`` combines two ``Annotation`` objects in
memory and returns a new one. Use ``start`` and ``stop`` to select an optional
sample range, with ``stop`` exclusive. Equal sample numbers retain their input
order, and duplicates remain in the result. To save it, call
``merged.write("combined.atr")``. Both inputs must have compatible record,
sampling frequency, and label metadata. The legacy ``mrgann`` interface
remains available for file-based merges, including ``replace1``, ``replace2``,
``delete``, and channel remapping with ``chan1`` or ``chan2``.
An empty merge result can be written and read back; its file can retain the
sampling frequency and custom label definitions even when it has no events.


Source Locations
----------------

For record and annotation reads, the first argument, ``path``, identifies the
source of ``read_record``, ``read_segments``, ``read_annotations``, and
``read_header``. Pass a local record stem, a supported cloud or
``physionet://`` URI, or a local or remote ``.wfdb`` archive path.
``read_record``, ``read_segments``, ``read_header``, and
``read_multi_segment_headers`` also accept a complete ``.hea`` filename.
``read_annotations`` takes a full annotation filename (such as ``100.atr``),
or a record stem or archive with ``annotator="atr"``. ``read_edf``,
``rdedfann``, and ``read_wav`` instead take a file path or URI *with* its
extension; they do not read ``.wfdb`` archives.

There is no automatic fallback from a missing local file to PhysioNet.
Remote data needs a URI: ``physionet://`` for PhysioNet, or a complete HTTP
URL for a custom server; see :ref:`reading-from-physionet` and
:ref:`reading-from-custom-http-server`.

To search local directories before reading, call ``find_record`` explicitly:

.. code-block:: python

    path = wfdb.find_record(
        "mitdb/100", search_path=["/data/physionet", "."]
    )
    record = wfdb.read_record(path, layout="uniform")

The first directory containing ``mitdb/100.hea`` or a ``.wfdb`` archive
wins; within one directory, the header takes precedence if both exist.
The returned path is absolute. Lookup checks for a header or archive;
the reader still needs access to any signal files referenced by that header.
No WFDB read function searches these directories automatically. If the
``WFDB`` environment variable contains only local directories separated by
the operating system's path separator, opt in with
``search_path=wfdb.wfdb_search_path()``. This helper does not implement the
C library's URL entries, whitespace separators, or indirect path files. If a
path entry contains whitespace but is not an existing directory, the helper
raises an error that suggests using the OS path separator. Pass an explicit
URI to a reader for remote records.

The writers also take a complete path. ``write_record(path, record)`` takes
a record stem, cloud URI, or local archive path and writes a single-segment
``RecordData`` or ``Record`` as it currently exists in memory.
``write_signals`` writes a new single-segment record from arrays, and
``write_segments`` a multi-segment record. ``write_annotations(path,
annotation)`` takes a complete annotation filename and writes the supplied
``Annotation`` without changing it. ``RecordData.write``, ``Record.write``
and ``Annotation.write`` provide method forms of these functions.
``physionet://`` writes and cloud archives are unsupported.

The legacy functions name their sources differently. ``rdrecord`` and
``rdann`` take a ``record_name``, ``rdann`` takes the annotation extension
separately, and ``wrsamp`` and ``wrann`` put files in ``write_dir`` using
the record name supplied to the writer. Legacy readers also accept
``pn_dir``, which emits a ``FutureWarning`` with an explicit replacement when
one can be formed; passing both a URI and ``pn_dir`` raises ``ValueError``.
Legacy calls using ``wfdb.io.download.set_db_index_url`` still work, but
versionless ``pn_dir`` values look up the latest version on PhysioNet, even
for a custom server.

See :ref:`wfdb-archives`, :ref:`cloud-storage-access`, and
:ref:`reading-from-physionet` for details and examples.


.. _wfdb-archives:

WFDB Archives
-------------

A ``.wfdb`` archive is a ZIP file containing the files of a single
record: its header file, the signal files listed in the header, and
optionally annotation files. The files are at the top level of the
archive, and the header file is named after the archive (for example,
``100.wfdb`` contains ``100.hea``).
Files are stored without compression, so that part of a signal can be
read without decompressing the whole file. Archives made by other tools
may compress their files, and can still be read.

To read a record from an archive, pass the path of the archive,
including the ``.wfdb`` extension, to ``read_record``, ``read_segments`` or
``read_header``. Annotations are read the same way with ``read_annotations``.
To write a record into an archive, pass the path of the archive to
``write_signals`` or ``write_record``, and pass any annotation files to write
with it as ``annotations``.

.. code-block:: python

    import wfdb

    # Write a record into an archive
    wfdb.write_signals("100.wfdb", signal, fs=360, kind="physical",
                       formats="212", channel_names=["MLII"], units=["mV"])

    # Read the record back, or part of it
    record = wfdb.read_record("100.wfdb", layout="uniform")
    record = wfdb.read_record("100.wfdb", layout="uniform",
                              start=1000, stop=2000)
    record = wfdb.read_record("s3://bucket/records/100.wfdb",
                              layout="uniform", start=1000, stop=2000)

    # Write a record and its annotations into one archive, and read the
    # annotations
    record = wfdb.read_record("sample-data/100", layout="uniform",
                              kind="digital")
    annotation = wfdb.read_annotations("sample-data/100", annotator="atr")
    wfdb.write_record("100.wfdb", record, annotations={"atr": annotation})
    annotation = wfdb.read_annotations("100.wfdb", annotator="atr")

An archive holds a single record, and its header file must be named
after the archive, so the archive's name is the record name with the
``.wfdb`` extension.

For a multi-segment record, the archive contains the main header
together with the header and signal files of each segment.
``write_segments`` writes them all when the path ends in ``.wfdb``. It
names the segments after the record, as ``v102s_0001`` and so on.
``write_segments`` cannot yet write annotation files. To put a
multi-segment record and its annotations in one archive, write them to
a directory, then collect the files with ``create_archive``.

.. code-block:: python

    import glob

    import wfdb
    from wfdb.io.archive import create_archive

    segments = wfdb.read_segments("sample-data/multi-segment/fixed1/v102s",
                                  layout="uniform")

    # Write the record and all its segments into v102s.wfdb
    wfdb.write_segments("v102s.wfdb", segments)

    # Or write the record and an annotation file, then archive them
    wfdb.write_segments("out/v102s", segments)
    wfdb.write_annotations("out/v102s.atr", annotation)
    create_archive(sorted(glob.glob("out/v102s*")), "v102s.wfdb")

    # Read the record as one combined record, or as its segments
    record = wfdb.read_record("v102s.wfdb", layout="uniform")
    segments = wfdb.read_segments("v102s.wfdb", layout="uniform")

    # Read the header of one segment
    header = wfdb.read_header("v102s.wfdb", segment="v102s_0001")

Archives can be read from local files, HTTP URLs, supported cloud
storage, and ``physionet://`` URIs. Remote archives must support seeking;
HTTP servers must support byte-range requests. Creating an archive in cloud
storage or on PhysioNet is not supported.


.. _cloud-storage-access:

Cloud Storage Access
--------------------

WFDB-Python supports reading and writing records and annotations in cloud
storage via the ``fsspec`` library. Pass a cloud URI as the path when
reading or writing.

**Supported protocols:** ``s3://`` (Amazon S3), ``gs://`` (Google Cloud
Storage), ``az://`` (Azure Blob Storage), ``azureml://`` (Azure ML), and
``memory://`` (in-memory filesystems, useful for testing).

**Prerequisites:** Install the ``fsspec`` backend for your cloud provider:

.. code-block:: bash

    pip install s3fs      # Amazon S3
    pip install gcsfs     # Google Cloud Storage
    pip install adlfs     # Azure Blob Storage

``fsspec`` itself is already included as a core dependency of ``wfdb``.

**Usage examples:**

.. code-block:: python

    import wfdb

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
``GOOGLE_APPLICATION_CREDENTIALS`` for GCS). The ``fsspec`` library
handles credential discovery automatically.

Cloud writing also works with ``write_signals``, ``write_segments`` and
``write_annotations``, and with the legacy writers. WFDB-Python first writes
the files to a temporary local directory, then uploads them. A write needs
enough local space for the complete record. The main header is uploaded
last, but replacing a record with multiple files is not atomic: readers may
see a mix of old and new files while an upload is in progress.
``physionet://`` destinations and ``.wfdb`` archives in cloud storage are not
supported.

.. note::

    Pass cloud URIs as the first path argument. Legacy readers still accept
    the deprecated ``pn_dir`` argument for PhysioNet; the newer readers
    require the complete URI. See below for migration.


.. _reading-from-physionet:

Reading From PhysioNet
----------------------

Records and annotations on PhysioNet can also be read with a
``physionet://`` URI, using the ``physionet`` package (installed with the
``cloud`` extra, ``pip install "wfdb[cloud]"``). The URI is the database,
its version and the record name, as in ``physionet://mitdb/1.0.0/100``. Use
``latest`` as the version to read the newest one.

.. code-block:: python

    import wfdb

    record = wfdb.read_record(
        "physionet://mitdb/1.0.0/100", layout="uniform", stop=3600
    )
    ann = wfdb.read_annotations("physionet://mitdb/1.0.0/100.atr")

Files are read with HTTP range requests: open databases from the AWS open
data mirror, and restricted ones from PhysioNet. For signal files, only the
parts that hold the samples that are needed are read, so reading a few
seconds of a long recording does not download the whole file. Header and
annotation files are read in full (``read_annotations`` reads the whole
annotation file, even with ``stop``). Files that the ``physionet`` package has
already downloaded into its cache are read from there.

Restricted databases can be read once you have access to them on PhysioNet
and have signed in, by running ``physionet login`` once in a terminal (or
setting ``PHYSIONET_TOKEN``). See the `physionet package
<https://github.com/MIT-LCP/physionet>`_ for details.

For records in subfolders, include the whole path in the URI, for example
``physionet://mimic-iv-ecg/1.0/files/p1000/p10000032/s40689238/40689238``.

The legacy ``pn_dir`` argument still works, but is deprecated. For example,
``wfdb.rdrecord("100", pn_dir="mitdb/1.0.0")`` reads the same record as
``wfdb.rdrecord("physionet://mitdb/1.0.0/100")``. Passing ``pn_dir`` emits a
``FutureWarning`` with an explicit replacement URI when one can be formed
without another network request. When ``pn_dir`` has no version, the latest
version is looked up on PhysioNet once per database and used until the
program ends; the warning suggests ``latest``. Pin a version when a stable
source matters. If the database index URL has been changed with
``wfdb.io.download.set_db_index_url``, legacy calls read from that server,
but a versionless lookup still asks PhysioNet. Specify a version when using
a custom server, or pass a complete HTTP URL as shown below.

.. _reading-from-custom-http-server:

Reading From a Custom HTTP Server
---------------------------------

Pass a complete HTTP or HTTPS URL as the path when a record is hosted outside
PhysioNet. The header, signal files, and annotations must be available at
their referenced paths on that server. The version is part of the URL, so
the remote source is explicit:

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

HTTP reads use range requests for signal files. The server must support byte
ranges to read part of a signal file efficiently. These URLs do not use the
``physionet`` package's saved sign-in; use ``physionet://`` for restricted
PhysioNet records. Writing to HTTP URLs is unsupported.
HTTP URLs with query strings, such as signed URLs, work for ``.wfdb`` archives
because an archive is one file. They are not supported for records with
separate header, signal, and annotation files: those reads need to locate
related files beside the header.
For custom servers, the complete URL replaces the combination of
``set_db_index_url(...)``, a record name, and ``pn_dir``. The older calls
remain available with a migration warning.


Reading From Memory
-------------------

Records and annotations can also be read from the in-memory filesystem of
``fsspec``, for example when the files come from an upload form instead of
from disk. Store all files of the record in the same directory, and pass a
``memory://`` URI as the path:

.. code-block:: python

    import fsspec
    import wfdb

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

``download_records`` downloads the files needed for WFDB records listed in a
database's ``RECORDS`` file. ``list_records`` expands nested folder entries
into record names. Both functions take a
database slug with an optional subfolder and a separate ``version`` argument;
without a version they use the latest one. For a whole PhysioNet project,
including PDFs, CSVs, and other files, use
``physionet.download``. The existing ``dl_database`` and ``get_record_list``
names remain available.

``list_databases()`` lists the databases published on PhysioNet as
``physionet.api.PublishedProject`` objects, with each database's ``slug``,
``version``, ``title``, and ``access_policy``. It uses
``physionet.list_projects("database")``. The list includes databases that
need credentials or an agreement to access, and databases without WFDB
records; only those with a ``RECORDS`` file work with ``list_records`` and
``download_records``. Pass ``all_versions=True`` to list every version.
``get_dbs()`` keeps returning ``[slug, title]`` pairs.

``download_records`` selects all records and no annotations by default. Pass
``annotators="all"`` to include every annotation type, or a list such as
``annotators=["atr"]`` to choose one. An empty ``records`` sequence downloads
nothing. It returns paths to the selected files after the download completes.
Listing every record in a deeply nested database may require many requests;
the folder listings run concurrently with at most eight requests at a time.
