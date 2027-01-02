Recent Changes
==============

This page lists recent changes in the `wfdb` package (since version 4.0.0) that may be relevant if you are upgrading from an older version of the package.  For the complete history of changes in the package, please refer to the `development repository`_ on GitHub.

.. _development repository: https://github.com/MIT-LCP/wfdb-python

.. towncrier release notes start

Version 7.3.0 (Jan 2027)
------------------------

This release adds ``processing.signal_delay_record``, which measures the
delay between two signals of a record, such as an ECG and a blood pressure or
plethysmogram, from their detected beats or from annotation files. It also
stops ``XQRS`` from counting T waves as beats below 250 Hz, and fixes
``csv2ann``, ``csv_to_wfdb``, ``mrgann``, ``normalize_bound``,
``SegmentedRecordWriter`` and resumed downloads from other servers. Reading
selected channels and writing EDF files use less memory.

A few changes can affect existing code:

- ``XQRS`` and ``xqrs_detect`` detect fewer beats in some ECGs sampled below
  250 Hz, where T waves were counted as beats, and can miss some wide
  ventricular beats there. Results at 250 Hz and above are unchanged.
- ``csv_to_wfdb`` and ``csv2ann`` raise ``ValueError`` when the first data
  row has more fields than the header, instead of shifting the columns.
- ``mrgann`` rounds ``start_ann`` and ``end_ann`` times to the nearest sample,
  so a start or end can move one sample later.
- ``csv2ann`` keeps numeric descriptions such as ``001`` as text, and sorts
  the events of two-column files by onset.

**Complete partly downloaded files from other servers**
  After ``set_db_index_url``, ``dl_files``, ``dl_database`` and
  ``download_records`` no longer corrupt a partly downloaded file by appending
  the whole file to it, when the server doesn't support range requests, or by
  appending the rest more than once, when the file holds several signals. Each
  file is now downloaded once, instead of once for each of its signals.

**Keep the midpoint finite when normalizing a constant signal**
  With wide bounds such as -3e38 and 3e38 supplied as NumPy float32 values,
  ``normalize_bound`` now maps a constant signal to zero instead of infinity.

**Reject extra CSV fields before converting signals or annotations**
  When the first data row has more fields than the header, ``csv_to_wfdb``
  and ``csv2ann`` now raise a ValueError instead of silently shifting columns.

**Reduce memory use when writing EDF files**
  ``wfdb_to_edf`` now assembles and writes one data block at a time, reducing
  peak memory use for long recordings.

**Fix start_ann and end_ann times in mrgann**
  ``mrgann`` now rounds times to the nearest sample instead of truncating them,
  so 0.29 seconds at 100 Hz is sample 29, not 28. A string of 3600 seconds or
  more, such as ``"3700"``, no longer raises an error.

**Fix normalize_bound with a large output span**
  ``normalize_bound`` now scales float16 and float32 signals in float64 when
  the difference between the output bounds overflows the signal's dtype.

**Use less memory when reading selected channels**
  When reading a subset of channels from an interleaved signal file in
  format 16, 61 or 32 without skew, ``read_record`` now reads frames in
  blocks and retains only the requested channels.

**Handle uncalibrated signals in SegmentedRecordWriter**
  ``SegmentedRecordWriter`` no longer writes ``None`` into classic layout
  headers or raises ``TypeError`` or ``HeaderSyntaxError`` when segments
  contain uncalibrated signals (``adc_gain=None``). A signal that is
  uncalibrated in every segment stays uncalibrated in the layout header.
  When calibrated and uncalibrated segments are mixed, or when
  ``layout_calibration`` is given, uncalibrated segments use the WFDB
  default gain of 200.

**Respect NumPy time units in signal delay windows**
  ``signal_delay`` and ``signal_delay_record`` now accept a ``numpy.timedelta64``
  with a fixed-length unit for ``window``. Previously, a window in nanoseconds
  could be read as that many seconds, hiding changes in the delay.

**Measure the delay between two signals of a record**
  ``wfdb.processing.signal_delay_record`` detects the beats of two signals of
  a record, such as an ECG and a blood pressure or plethysmogram, and passes
  them to ``signal_delay``. Either signal can be replaced by an annotation
  file with its beats.

**Stop XQRS from counting T waves as beats at low sampling frequencies**
  The wavelet that ``XQRS`` and ``xqrs_detect`` use to pick out QRS complexes
  had a fixed width in samples. Below 250 Hz it was too wide in time and let
  T waves through, so some 100 to 128 Hz ECGs got about twice as many beats as
  they should. The width is now 16 ms at these frequencies. Some wide
  ventricular beats that were detected before can now be missed. Detected beats
  do not change at 250 Hz and above.

**Keep numeric event descriptions as text in csv2ann**
  ``csv2ann`` now preserves leading zeros in descriptions such as ``001``
  when returning annotations or writing an annotation file.

**Report invalid event times in csv2ann**
  ``csv2ann`` now reports the row and field for nonnumeric or infinite
  onsets and durations, with or without a CSV header.

**Sort two-column CSV events by onset in csv2ann**
  ``csv2ann`` now sorts events from two-column CSV files by onset while
  preserving the file order of events that share an onset, matching
  three-column CSV files. Unsorted two-column files used to fail when
  writing an annotation file or return unsorted annotations with
  ``record_only=True``.

Version 7.2.1 (Jan 2027)
------------------------

This release fixes ``bxb`` and ``average_beats`` for annotations read as
descriptions, and the headers that ``wfdb_to_wav`` writes for custom output
files. Reading multi-segment records, splitting long recordings with
``split_segments``, correcting beats and resampling signals with gaps use less
memory, with the same results as before.

A few changes can affect existing code:

- ``split_segments``, which is provisional, leaves at least one frame for each
  row of ``channels_present`` without any channel, so later samples can move
  to a later frame. It also rejects sequence numbers that go backwards across
  an integer limit.
- ``wfdb_to_wav`` with ``write_header=True`` raises ``ValueError`` for a custom
  output name that is not a valid record name.

**Speed up beat correction**
  ``processing.correct_beats`` now measures peak-to-peak amplitudes in
  batches to process long lists of detected beats faster.

**Use annotation descriptions in beat comparisons and averages**
  ``bxb`` and ``average_beats`` now use the correct beat labels when
  annotations are read with ``label_fields="description"``. If a description
  cannot be mapped to a single label, read the numeric codes with
  ``label_fields="label_store"``.

**Reduce memory use when correcting beats**
  ``processing.correct_beats`` now uses only the samples bordering gaps to
  interpolate missing values, reducing peak memory on long recordings.

**Use less memory when reading multi-segment records**
  ``read_record`` now copies each segment into the combined result before
  reading the next, so it no longer holds all the decoded segments at once.

**Update the README figure and describe the processing tools**
  The README, which is also the PyPI project page, has a new figure of heart
  rate through changes in posture, drawn from a bundled record by a script in
  docs/figures, and a short section on the processing tools.

**Use less memory when resampling signals with gaps**
  When the output spacing is less than two input samples, ``resample_sig``
  now maps the boundaries of missing runs to the output grid. This also
  reduces memory use in ``resample_singlechan`` and ``resample_multichan``.

**Reject backward jumps across integer limits**
  ``split_segments`` now rejects decreasing sequence numbers even when the
  difference wraps to a positive interval. It also reports when the elapsed
  ticks exceed the range of a signed 64-bit offset.

**Keep gaps for samples without any channels**
  In ``split_segments``, each all-false row of ``channels_present`` between
  retained samples now leaves at least one missing frame, even when the
  timestamps are affected by jitter or clock drift.

**Use less memory when splitting long recordings**
  ``split_segments`` now compares successive samples in blocks, avoiding
  several full-length arrays of time differences and gap sizes.

**Note when wabp_detect can find two onsets per pulse**
  The wabp_detect docstring now says that, as in WFDB C's wabp, a reflected
  wave can give a second onset in each pulse, as with the subject upright, and
  suggests checking the onsets against ECG beats.

**Fix wfdb_to_wav headers for custom output files**
  ``wfdb_to_wav`` with ``write_header=True`` and a custom ``output_filename`` now
  writes the header next to the .wav file and refers to that file. Previously,
  the header was written to the current directory under the name of the input
  record and referred to the default .wav file. A custom name that is not a
  valid record name now raises ValueError before anything is written.

Version 7.2.0 (Dec 2026)
------------------------

This release reads short windows of remote FLAC records, such as those of
the MIMIC-IV Waveform Database, with far smaller downloads, and fixes reading
them from ``https://`` and ``s3://`` URLs. ``signal_delay`` now says why a
window has no delay, ``split_segments`` accepts NumPy and Python time
differences for its times and limits, and many functions are faster or use
less memory. ``correct_peaks``, ``correct_beats`` and ``delineate`` now
handle signals with an offset or missing samples, and the T-wave check of
``XQRS`` no longer depends on the gain or polarity of the signal.

A few changes can affect existing code:

- ``smooth`` raises ``ValueError`` for a ``window_size`` that is not a
  positive integer, including ``True``.
- With ``t_inspect_period`` set, ``XQRS`` can accept beats that it used to
  reject as T waves.
- ``split_segments``, which is provisional, gives start times as
  ``datetime.timedelta`` when the times are time differences.

**Reduce memory use when reading annotations**
  ``read_annotations`` now decodes byte pairs directly from the input array.
  This saves memory especially when reading only the beginning of a long
  annotation file with ``stop``.

**Reduce memory use when writing annotations**
  ``write_annotations`` now packs annotation fields into a single byte
  buffer. This reduces peak memory use when writing long recordings.

**Speed up peak correction on long recordings**
  ``correct_peaks`` now searches groups of peaks together, limiting the number
  of samples copied at a time. Peaks near either end of the signal still use
  the available part of the search window.

**Faster annotation comparisons**
  ``processing.compare_annotations`` now finds nearest detections in batches
  for common integer sample arrays. It keeps the existing matching order
  when several references compete for a detection.

**Fix correct_beats for signals with missing samples**
  Missing samples no longer stop ``correct_beats`` from removing extra beats and
  filling missed beats near them.

**Fix correct_peaks near the ends of signals with an offset**
  ``correct_peaks`` no longer moves peaks within half a smoothing window of the
  start or end of the signal toward that end when the signal has an offset, such
  as blood pressure.

**Fix delineate with a NumPy float sampling frequency**
  ``delineate`` now accepts a NumPy ``float32`` or ``float16`` sampling
  frequency, as its docstring says, instead of raising ``TypeError``.

**Fix delineate for signals with an offset**
  An offset in the signal no longer adds, moves or hides marks in ``delineate``
  at sampling frequencies other than 250 Hz.

**Fix filter gain with NumPy frequencies**
  ``get_filter_gain`` now evaluates the requested frequency without overflowing
  narrow NumPy integers or rounding the angular frequency to single precision.

**Read FLAC records from HTTP and S3 URLs**
  Reading a record with FLAC signal files, such as those of the MIMIC-IV
  Waveform Database, from an ``https://`` or ``s3://`` URL no longer fails with
  a ``FileNotFoundError`` or ``TypeError``.

**Read parts of remote FLAC files with smaller requests**
  Reading a short window of a record with FLAC signal files from an
  ``https://`` URL or cloud storage no longer downloads 5 MB or more of each
  file. HTTP servers without range requests now work for FLAC files of any
  size, by downloading the whole file, and a failed download raises its own
  error instead of a ``LibsndfileError``.

**Keep the order of simultaneous annotations in mrgann**
  ``mrgann`` could shuffle annotations that share a sample. They now keep their
  original order, with those from the first file before those from the second,
  as in ``merge_annotations``.

**Resample signals with a single input sample**
  Upsampling one sample now returns a constant signal and the corresponding
  sample positions. Changing the sampling rate of a long signal also uses
  less memory because the input time grid is no longer allocated.

**Fix frame rounding from sequence numbers**
  ``split_segments`` could round a sample halfway between two frames down
  instead of up. With NumPy single-precision rates, it could also shift
  segments in long records or report that two samples shared a frame.

**Say why signal_delay reports no delay**
  ``signal_delay`` now returns a ``reasons`` array alongside the delays, so a
  window with no delay says whether there were too few beats, too few of them
  matched, the delay that fits best lies outside ``delay_range``, or another
  delay matches nearly as many beats, as with a very regular rhythm. Each
  cause calls for a different remedy, such as checking the detections or
  narrowing ``delay_range`` where the delay is known to lie in it.

**Speed up signal_delay on long recordings**
  ``signal_delay`` now finds window boundaries in the sorted beat times instead
  of scanning both recordings for every window. It also builds the candidate
  pairs without allocating a separate array for each beat.

**Validate smooth window size**
  ``smooth`` now requires a positive integer ``window_size``. Booleans,
  non-integers and non-positive values raise ``ValueError``.

**Use the units of NumPy time limits in split_segments**
  ``max_gap`` and ``max_duration`` now accept ``numpy.timedelta64`` scalars with
  fixed-length units. Previously a nanosecond count could be read as seconds.

**Keep half-frame intervals in split_segments**
  ``split_segments`` no longer depends on the magnitude of the times at
  half-frame boundaries: an interval of exactly half a frame, such as
  [2.001, 2.002] at 500 Hz, is not an error, and an interval of exactly
  one and a half frames does not leave a false gap.

**Accept time differences as sample times in split_segments**
  ``split_segments`` now converts ``timedelta64`` times of any unit, and lists
  of ``datetime.timedelta``, to seconds, and gives segment start times as
  ``datetime.timedelta``. It used to read the stored counts of a
  ``timedelta64`` as seconds, so times in milliseconds were a thousand times
  too far apart.

**Fix T-wave inspection in XQRS**
  With ``t_inspect_period`` enabled, ``XQRS`` now compares the maximum absolute
  slopes of both peaks on the same scale. Changing the signal gain or polarity
  could previously change the result of this comparison. Windows shorter than
  two samples now skip the comparison instead of raising an error.

**Use less memory when reading format 212**
  The readers now unpack the 12-bit samples directly into the output array,
  including the last sample of a record with an odd number of samples.

**Reduce memory use when writing format 212 signals**
  The writer now packs an unpaired last sample directly into the output.
  It also reuses contiguous little-endian 16-bit input in frame order.

Version 7.1.0 (Dec 2026)
------------------------

This release adds two processing functions: ``wabp_detect``, a port of
WFDB's ``wabp`` that finds the onset of each pulse in an arterial blood
pressure signal, and ``signal_delay``, which measures the delay between the
beats of two signals. ``write_record`` can now write multi-segment records,
the modern writers split FLAC signal files as needed, and ``XQRS`` detects
beats at high sampling frequencies when learning fails. EDF+ recordings that
start partway through a second get the right start time and annotation
positions.

If you set ``qrs_thr_init`` or ``qrs_thr_min`` for ``XQRS`` yourself, the
same value now gives a different effective threshold (see below).

**Write archives with the current API in the WFDBArchive example**
  The ``WFDBArchive`` example writes the record with ``write_signals`` instead
  of ``wrsamp``, and lists the archive's files. The class description says
  that ``write_signals`` and ``write_record`` write records to archives.

**Fix annotation rounding in average_beats**
  ``average_beats`` could center a window one sample too early when an
  annotation fell halfway between samples at a different sampling frequency.

**Keep later matches after repeated reference annotations**
  ``compare_annotations`` no longer discards a test annotation that falls
  after the matching window when multiple reference annotations share a
  sample. It can now match a later reference annotation.

**Delineate ECGs with missing samples**
  ``delineate`` replaced missing samples with zeros. Unless the signal around
  a gap was close to zero, that put a step at each end of the gap, which could
  be marked as a wave or move the boundaries of the waves next to it. Gaps are
  now interpolated, and waves with a peak or boundary inside one are left out.

**Describe only the current API in the I/O guide**
  The I/O guide now describes the current functions only, organized by task,
  and has a new section on JSON header files. Notes on the older functions and
  the mutable ``Record`` objects are in the migration guide, and the older
  functions and classes have their own page in the API reference. A new quick
  start page and a reordered front page lead into the guide.

**Use the current API in more examples**
  The examples for ``compare_annotations``, ``Comparator``, ``bxb``,
  ``correct_beats``, ``plot_items`` and ``plot_wfdb`` read their data with
  ``read_record`` and ``read_annotations`` instead of ``rdsamp``, ``rdrecord``
  and ``rdann``.

**Split FLAC signal files automatically in modern writers**
  ``write_signals``, ``write_record``, ``Record.write``, ``RecordData.write``,
  ``write_segments`` and ``SegmentedRecordWriter`` now split FLAC signal groups
  (formats 508, 516 and 524) into multiple ``.dat`` files when a group has more
  than 8 channels or channels with different ``samples_per_frame`` in expanded
  layout. Previously, these writes failed with a FLAC channel limit or sampling
  rate error.

**Fix writing flattened records with missing channels**
  ``write_record`` and ``Record.write`` no longer fail with ``KeyError`` when
  writing a flattened ``Record`` whose channels have missing formats, such as
  absent channels in variable-layout multi-segment records. Header defaults for
  ``adc_res`` now match the resolved output format, and invalid formats on
  digital ``Record`` objects raise ``ValueError`` before writing files.

**Handle NumPy integer radii in local peak searches**
  ``find_local_peaks`` now avoids overflow when computing window bounds
  with unsigned or narrow integer radii. A radius larger than the signal
  no longer requires a correspondingly large filter.

**Align EDF+ annotations when a recording starts partway through a second**
  ``rdedfann`` now counts onsets from the first sample of the file. When an
  EDF+ recording started partway through a second, its annotations were placed
  up to a second too late.

**Keep the fraction of a second in the start time of EDF+ recordings**
  ``read_edf`` now includes it in ``base_time``. When an EDF+ recording started
  partway through a second, its start time was up to a second too early.

**Keep resampled signals at the expected length**
  When a sampling frequency is a NumPy scalar such as ``int16`` or
  ``float32``, ``resample_sig`` could return the wrong number of samples.
  This also affected annotation positions in ``resample_singlechan`` and
  ``resample_multichan``.

**Measure the delay between two signals**
  ``wfdb.processing.signal_delay`` takes the beats detected in two signals,
  such as an ECG and a blood pressure, and reports the delay between them in
  each window of the record. It finds delays longer than a beat, and reports
  none where the beats cannot tell two delays apart.

**Detect pulse onsets in arterial blood pressure**
  ``wfdb.processing.wabp_detect`` is a port of WFDB's ``wabp``, by Wei Zong.
  It finds the onset of each pulse in an arterial blood pressure signal.

**Write segmented records with write_record**
  ``write_record`` accepts the ``SegmentedRecordData`` that ``read_segments``
  returns, and writes it as a multi-segment record. ``write_record``,
  ``write_segments`` and ``SegmentedRecordData.write`` can write the record's
  annotations with it, including into a ``.wfdb`` archive. A legacy
  ``MultiRecord`` is still not accepted; the error suggests ``read_segments``.

**Suggest read_record for a channel subset in write_record errors**
  When ``write_record`` rejects a ``Record`` whose channel fields disagree,
  or whose skew no longer matches its source channels, the error now
  suggests ``read_record(..., channels=[...])`` instead of ``rdrecord``.

**Detect beats with XQRS when learning fails**
  ``XQRS`` converted its default and minimum thresholds from mV to the wrong
  scale, which made them far too high at high sampling frequencies. When
  learning failed or was turned off, a 1000 Hz ECG could give no beats at all.
  ``qrs_thr_init`` and ``qrs_thr_min`` now mean about the same amplitude at
  every sampling frequency. If you set either of them yourself, the same value
  now gives a different effective threshold.

**Report the minimum signal length for XQRS filtering**
  When a selected range is too short to filter, ``XQRS.detect`` and
  ``xqrs_detect`` now report how many samples the filters need and how
  many were selected. The error remains a ``ValueError``.

**Select the samples for XQRS with start and stop**
  ``XQRS.detect`` and ``xqrs_detect`` accept ``start`` and ``stop``, as the
  readers do, for the range of samples to detect beats in. ``sampfrom`` and
  ``sampto`` remain aliases, and ``stop=None``, the new default, is the end of
  the signal, as ``sampto="end"`` is.

**Learn from the selected range in XQRS**
  ``XQRS.detect`` and ``xqrs_detect`` with ``start`` and ``stop`` now give
  the same beats as detection on that part of the signal alone. Learning
  compared the peaks in the range with the length of the whole signal, and
  skipped the last peak it could use. The check for a flat signal also now
  looks only at the selected range.

Version 7.0.0 (Dec 2026)
------------------------

This major release follows version 2.0.0 of the WFDB specification. Header
files can now be read and written in its JSON encoding, with
``header_encoding="json"``, alongside classic headers, which remain the
default, and in ``.wfdb`` record archives. New functions find the P, QRS and
T wave boundaries of each beat (``delineate``), average beats
(``average_beats``, which replaces the now deprecated ``sigavg``), summarize
signal quality (``signal_quality``), write multi-segment records one segment
at a time (``SegmentedRecordWriter``), and split timestamped samples into
segments (``split_segments``, which is provisional). Many fixes bring the
processing functions and converters closer to WFDB C.

Some changes can break existing code:

- ``physionet``, ``aiohttp`` and ``matplotlib`` are no longer installed with
  ``wfdb``. Install ``wfdb[cloud]``, ``wfdb[plot]`` or ``wfdb[all]`` for them.
- Header comments keep the space after the ``#``, so ``# Age: 63`` now gives
  ``" Age: 63"``.
- ``read_wav`` returns the samples as stored, so 16-bit samples are 32 times
  larger than before.
- ``rdrecord`` and ``rdsamp`` raise ``ValueError`` when the same channel is
  selected more than once.
- The writers reject record names, units, gains and comments that the
  specification does not allow, and write checksums as signed 16-bit numbers.

**Report an ADC resolution that is not given as unknown**
  ``read_header`` and the metadata of ``read_record`` and ``read_segments``
  now report ``adc_res`` as ``None`` when a header omits the ADC resolution
  or gives it as 0, as the WFDB specification now requires. They previously
  reported the format's default, such as 12 bits. The ADC resolution
  describes the converter that digitized the signal, which the format does
  not determine. ``rdheader`` and ``rdrecord`` are unchanged.

**Apply custom type definitions outside a definitions table**
  ``read_annotations`` and ``rdann`` now apply a custom type definition at the
  start of an annotation file even when it is not inside a
  ``## annotation type definitions`` table, as WFDB C does and the WFDB
  specification requires. For example, the type 42 annotations of
  ``sample-data/12726.wabp`` now have the symbol ``CAL``. ``custom_labels`` is
  now always a DataFrame, including when only ``label_store`` is returned.

**Read exponents in annotation time resolutions**
  ``read_annotations`` and ``rdann`` now read the full time resolution when
  it is written in scientific notation. For example, ``3.6e2`` was read as
  3.6 Hz instead of 360 Hz. Small positive frequencies now survive a round
  trip without being rounded to zero. Writers reject non-finite frequencies.

**Report a truncated annotation file with the file and the byte offset**
  ``read_annotations`` on a damaged annotation file now raises a ``ValueError``
  naming the file and the byte where reading stopped, instead of an
  ``IndexError`` when the file is cut inside an annotation or a
  ``cannot reshape array`` error when the byte count is odd. The offset is
  where the incomplete annotation starts. Truncated SKIP words, AUX notes,
  custom type definitions and annotation fields are all covered.

**Average the beats of a record**
  New ``wfdb.processing.average_beats`` averages each channel of a
  ``RecordData`` over windows around the beats, or around the annotations with
  the given labels. Unlike ``sigavg``, it works on records and annotations that
  are already in memory, returns an ``AverageBeat`` for each channel, and
  leaves out missing samples and those outside the record.

**Run benchmark_mitdb on a single CPU**
  ``processing.benchmark_mitdb`` now runs on a machine with one CPU. It used to
  raise "Number of processes must be at least 1".

**Match bxb for flutter waves and non-integer sampling frequencies**
  ``bxb`` and ``bxb_record`` now pair ventricular flutter waves (``!``, FLWAV)
  like beats, as the WFDB bxb program does: a flutter wave matched with a beat
  is counted in row O or column o, and it takes part in RR intervals. They
  also convert seconds to samples as bxb does, rounding to whole samples, so
  the RMS RR interval error and total shutdown time agree with bxb when the
  sampling frequency is not an integer.

**Keep the space after ``#`` in header comments**
  A comment is now all the text after the ``#``, as the WFDB specification
  says. Readers used to drop one leading space, so a header line
  ``# Age: 63`` gave the comment ``"Age: 63"`` and now gives ``" Age: 63"``.
  Call ``strip()`` on a comment if you don't want the space.

**Prevent index overflow in compute_hr**
  ``compute_hr`` now places heart rates at the correct samples when a QRS
  index is the largest value of its NumPy integer type.

**Convert records without ADC fields to EDF and WAV**
  ``wfdb_to_edf`` and ``wfdb_to_wav`` raised a ``TypeError`` for records whose
  header omits the ADC resolution or ADC zero, and ``wfdb_to_edf`` also did so
  for signals without a description. They now take an unknown resolution from
  the signal format, up to 16 bits. ``wfdb_to_edf`` also limits a resolution
  given in the header to 16 bits. ``wfdb_to_wav`` no longer writes silence
  when the ADC resolution is 0 or above 16 bits, and raises a ``ValueError``
  for samples that do not fit in 16 bits instead of wrapping them. The header
  written with ``write_header=True`` now has the checksum of the samples in the
  .wav file.

**Remove extra beats and fill missed beats with correct_beats**
  ``processing.correct_beats`` takes an ECG signal and the beats detected in
  it, and removes extra detections, such as T waves or noise detected as
  beats. Premature beats are kept. With ``fill_missed=True``, it also adds
  beats where one was missed, if the signal shows a beat there. On the
  MIT-BIH Arrhythmia Database, it reduced the false detections of
  ``gqrs_detect`` from 471 to 280.

**Remove extra detections next to the first and last beat**
  ``processing.correct_beats`` removed an extra detection in the middle of a
  record but kept one next to the first or last beat, because the local
  median RR interval was padded by repeating the first and last intervals.
  The window now reflects at the ends of the record, so the median comes from
  the intervals around the beat rather than from the short interval itself.

**Correct peaks in signals with missing samples**
  With ``peak_dir="compare"``, which is the default, one missing sample (NaN)
  close to a peak could make ``correct_peaks`` move every peak of the signal in
  the wrong direction. With any ``peak_dir``, it could move peaks close to a
  missing sample onto that sample. ``correct_peaks`` and ``shift_peaks`` now
  skip missing samples, and keep a peak where it is if there are only missing
  samples within ``search_radius``.

**Convert digital records with absent channels to physical values**
  ``Record.dac`` raised ``KeyError: None`` for a multi-segment record read with
  ``physical=False`` when a channel was in none of the segments of the window.
  That channel is now ``NaN``.

**Find P, QRS and T wave boundaries with delineate**
  ``processing.delineate`` takes a single-lead ECG and its QRS locations, and
  returns an annotation with the onset, peak and end of the P wave, QRS
  complex and T wave of each beat, in the conventions of ``ecgpuwave``. It
  uses the wavelet-based method of Martinez et al. (2004). On the QT
  Database, its errors against the manual annotations are similar to those of
  ``ecgpuwave`` for the QRS onset and T wave end. ``ecgpuwave`` is better at
  the QRS end, mostly because ``delineate`` often cuts paced QRS complexes
  short.

**Write the exact block duration in wfdb_to_edf**
  ``wfdb_to_edf`` no longer rounds the duration of a data block down to whole
  seconds. Records with many channels or a high sampling frequency need blocks
  shorter than one second, so their duration was written as 0 and the file was
  read with the wrong sampling frequency. Frequencies that do not give a whole
  number of frames in ten seconds, such as 0.25 Hz, were also wrong.

**Pad each signal in the last EDF data block**
  ``wfdb_to_edf`` now pads each signal's part of the last data block, when
  the record does not fill it, as ``mit2edf`` does. It padded the end of the
  file instead, so every signal after the first was read from the wrong place
  in the last block. The data blocks now match those of ``mit2edf``.

**Write missing samples as -32768 in wfdb_to_edf**
  ``wfdb_to_edf`` now writes missing samples as -32768 for every signal
  format, as ``mit2edf`` does. In formats such as 80 and 212, they were
  written as the lowest digital value and could not be told apart from
  ordinary samples. Records in formats 24 and 32 with missing samples
  raised a ``ValueError``.

**Write the physical range within its EDF header fields**
  ``wfdb_to_edf`` cut the physical minimum and maximum off after 8 characters,
  which could remove the exponent of a very large or very small value.
  ``read_edf`` then raised an error or read the signal with the wrong scale,
  for example for signals in volts with a gain of 1e9. The values are now
  rounded to fit.

**Write the start date and time in wfdb_to_edf**
  ``wfdb_to_edf`` now writes the record's start date and time to the EDF
  header. It always wrote ``01.01.85`` and ``00.00.00`` and ``Startdate not
  recorded``. A start time without a date is now kept as well, and the EDF+
  warning about a missing start date is only printed when the date is missing.
  A year outside 1985 to 2084 is written as ``yy`` in the date field, as EDF+
  requires, and ``read_edf`` then takes the year from the ``Startdate``.
  ``read_edf`` now reads a two-digit year with the EDF rule (``85`` to ``99``
  as 1985 to 1999 and ``00`` to ``84`` as 2000 to 2084) instead of a cut-off
  at 1970.

**Detect flat peaks at infinity in find_peaks**
  ``find_peaks`` now detects flat tops at positive infinity and flat bottoms
  at negative infinity without an invalid subtraction. Missing samples
  (NaN) still separate peaks.

**Avoid false peaks across gaps in find_peaks**
  ``find_peaks`` could combine slopes on opposite sides of missing samples
  (NaN) into a single flat peak. It now treats each gap as a break in the
  signal.

**Speed up find_peaks**
  ``find_peaks`` now pairs the two sides of each flat peak with NumPy
  instead of a Python loop, and is about 20 times faster. The peaks
  found are unchanged.

**Choose a frame rate for signals with different sampling frequencies**
  New ``frame_rate`` returns the highest frame rate that every given sampling
  frequency is a whole multiple of, including frequencies that are not whole
  numbers. It warns when the frame rate is so low that one of the frequencies
  was probably rounded, or raises with ``strict=True``.

**Document where the gqrs_detect defaults come from**
  The ``gqrs_detect`` docstring now says that its default parameters are those
  of WFDB's ``gqrs.conf``, and gives the four values that reproduce ``gqrs``
  run without a configuration file.

**Avoid false beats around missing samples in gqrs_detect**
  With a physical signal, ``gqrs_detect`` treated missing samples (NaN) as the
  lowest possible value, so the edges of a gap could be reported as beats. It now
  holds the last valid sample in a gap, like WFDB's ``gqrs``. Masked samples of
  a digital signal, as ``read_record(..., kind="digital")`` gives, are held in
  the same way.

**Read and write headers faster**
  ``read_header``, ``read_record`` and ``write_signals`` no longer look up each
  header field in a pandas DataFrame. Reading a 12-signal header takes about an
  eighth of the time, and the gain grows with the number of signals. The
  results are unchanged.

**Read exponents in header numbers**
  Header readers now accept both ``e`` and ``E`` in sampling frequencies,
  counter frequencies, base counter values and ADC gains. For example, a
  sampling frequency of ``3.6e2`` is now read as 360 Hz. A
  sampling frequency that is not greater than zero is now an error, and a
  counter frequency that is not greater than zero is treated as not given,
  as in WFDB C.

**Validate units, lengths and sampling frequencies in heart rate functions**
  ``calc_rr`` and ``calc_mean_hr`` now raise ``ValueError`` for an unrecognized
  ``qrs_units`` or ``rr_units``, and for a missing, non-positive, or non-finite
  ``fs`` when a unit conversion needs it, instead of silently returning
  incorrect results. The checks run before the early returns for empty input.
  ``compute_hr`` now raises ``ValueError`` for an ``n_samples`` that is not a
  non-negative integer, and for an ``fs`` that is not a positive finite number.

**Read and write JSON header files**
  Header files in the JSON encoding of the WFDB specification are read wherever
  classic header files are, including segments of multi-segment records and
  headers inside ``.wfdb`` archives. The writers have a ``header_encoding``
  argument to write them; classic headers remain the default.

**Use only QRS annotations as reference beats in benchmark_mitdb**
  ``benchmark_mitdb`` now selects reference beats by annotation type. Previously
  it discarded the first annotation and counted all others, including rhythm
  changes and noise markers, as beats.

**Preserve small variations when normalizing floating-point signals**
  ``processing.normalize_bound`` no longer loses differences between nearby
  floating-point samples with a common offset. The signal extrema now map to
  the requested bounds even when their midpoint cannot be represented.

**Fix normalization of wide floating-point ranges**
  ``processing.normalize_bound`` now scales finite signals whose range
  exceeds the largest value of their floating-point dtype. Previously,
  these signals returned ``nan`` for every sample.

**Optional dependencies for cloud access and plotting**
  ``physionet``, ``aiohttp``, and ``matplotlib`` are no longer installed with
  ``wfdb``, which now only installs what is needed to read and write local records and
  annotations. Install the ``cloud`` extra (``pip install "wfdb[cloud]"``) to read
  ``physionet://`` URIs and HTTP URLs and to download from PhysioNet, the ``plot``
  extra to plot, or the ``all`` extra to install the same packages as before. A
  function that needs a package that is not installed raises an ``ImportError`` that
  names the extra to install.

**Plot annotations without channels**
  ``RecordData.plot`` and ``plot_wfdb`` no longer fail on an annotation whose
  ``chan`` is ``None`` or on an empty annotation plotted with a record.

**Make Record and MultiRecord write helpers private**
  Internal read and write steps now have leading-underscore names. Their former
  names still work but issue a ``DeprecationWarning`` when called by user code.
  Methods for preparing records, writing headers, calculating calibration and
  checksums, and smoothing expanded signals remain public.

**Reject repeated channels in rdrecord**
  ``rdrecord`` and ``rdsamp`` now raise a ``ValueError`` when ``channels`` or
  ``channel_names`` selects the same channel more than once, as ``read_record``
  does. Single-segment records failed with an unclear ``TypeError`` instead.
  Multi-segment records used to return the repeated channels and now raise the
  error too; index the columns of the returned signals to repeat a channel.

**Read .wav samples as stored**
  ``read_wav`` now returns the samples of a .wav file unchanged, as ``wav2mit``
  does. It divided 16-bit samples by 32, and read 8-bit samples two at a time.
  For 16-bit files, including those written by ``wfdb_to_wav``, ``d_signal`` is
  now 32 times larger than before.

**Return one sampling frequency from read_wav**
  ``read_wav`` now sets ``fs`` of the returned record to a number. It was a list
  with one entry per channel, so ``to_dataframe`` and ``plot_wfdb``
  failed for the record.

**Keep annotations on exact sample boundaries when resampling**
  ``resample_ann`` now scales the sample indices before dividing by the input
  rate so that, for example, sample 700 at 700 Hz maps to 360 at 360 Hz.
  When downsampling truncates the last interval, ``resample_singlechan`` and
  ``resample_multichan`` keep its annotations on the final output sample.
  They raise ``ValueError`` for annotations outside the input signal.
  ``resample_sig`` raises ``ValueError`` if resampling would yield no samples.

**Round standalone annotation indices to the nearest sample**
  ``resample_ann`` now rounds to the nearest sample at the target frequency,
  with ties going to the later sample. Annotations previously rounded down
  can move one sample later. Pass ``output_length=len(y)`` to cap these
  indices at the last sample of a resampled signal ``y``.

**Preserve annotation labels when resampling signals**
  ``resample_singlechan`` and ``resample_multichan`` now keep label codes,
  descriptions, custom label definitions and label summaries. Previously,
  annotations read with only codes or descriptions lost all their labels.

**Keep missing samples on the resampled signal's grid**
  ``resample_sig``, ``resample_singlechan`` and ``resample_multichan`` no longer
  lose gaps between output samples or at the end of a recording when
  downsampling. A missing sample halfway between two outputs goes to the
  later one, as for annotations. Rounding errors in output times no longer
  mark a valid input sample next to a gap as missing.

**Place annotations on the nearest output sample when resampling**
  ``resample_singlechan`` and ``resample_multichan`` now put each annotation on
  the nearest output sample, rounding half up, so an annotation and its event in
  the resampled signal no longer end up one sample apart. Positions now follow
  the signal's actual output spacing rather than the rate ratio, so annotations
  can move by one sample in either direction. On record 100 at 360 to 250 Hz,
  compared with the previous release, 304 annotations move one sample later,
  208 move one sample earlier, and 1,762 do not move.

**Include R-R intervals equal to the filter limits**
  ``calc_rr`` and ``calc_mean_hr`` now keep intervals equal to ``min_rr`` or
  ``max_rr``. Previously, if all intervals equaled a limit, ``calc_rr`` returned
  an empty array and ``calc_mean_hr`` returned zero.

**Write multi-segment records from new data**
  New ``SegmentedRecordWriter`` writes a multi-segment record from segments
  added one at a time, with their start times. It fills the gaps between
  segments with ``~`` segments, writes each segment as it is added, and writes
  the layout and master headers when it is closed. Each signal of the layout
  segment gets the largest gain it has in any segment.

  **Write every field before the names in layout headers**
  ``write_segments`` wrote the signal names of a layout header directly after
  the units. WFDB C reads a name only after the ADC resolution, ADC zero,
  initial value, checksum and block size, which are now written as 0.

**Fix annotation selection in sigavg**
  ``processing.sigavg`` now selects beats by WFDB code by default. Explicit
  ``ann_type`` symbols can also select non-beat markers such as T-wave peaks,
  even when annotations share a sample. Time limits round to the nearest
  sample and an explicit ``stop_time`` is exclusive. The default includes the
  last annotation. With ``pn_dir``, the signal and annotations now come from
  the same source.

**Deprecate sigavg**
  ``processing.sigavg`` now emits a ``DeprecationWarning`` that points to
  ``average_beats``. It keeps working. The migration guide lists the
  differences.

**Average waveforms faster in sigavg**
  ``sigavg`` now adds up all beats at once for each position in the window,
  instead of one sample at a time. Averaging 36,000 beats of a two-signal
  record takes about 0.06 seconds instead of 0.8. The results are unchanged.

**Fix the window of offsets that sigavg averages over**
  ``sigavg`` built its window by stepping through floating-point times, so
  whether the offset at the end of the window fell inside it depended on
  rounding error. At 360 Hz the default window had 37 offsets instead of 36,
  and at 128 Hz a window of -0.04 to 0.04 seconds had 11 instead of 10. Each
  end of the window is now rounded to the nearest sample before the offsets
  are counted. A window that rounds to no samples at the record's sampling
  frequency is now reported, instead of being averaged over no offsets.

**Report a signal file that ends before the frames its header declares**
  Reading a signal file that is shorter than its header now raises a
  ``ValueError`` naming the file, its size in bytes, and the size the header
  needs for the number of frames it declares, instead of a ``cannot reshape
  array`` or ``could not broadcast`` error from NumPy.

**Summarize per-channel signal quality**
  New ``wfdb.processing.signal_quality`` summarizes missing, flat, clipped, and
  out-of-range sample fractions, valid-sample statistics, and optional problem
  intervals for ``RecordData`` and ``SegmentedRecordData`` inputs, returning
  ``SignalQuality`` and ``QualityInterval`` results.

**Keep the minimum of a signal that is close to zero**
  When writing physical values whose minimum was nonzero and within one digital
  step of 0, such as -0.0002 to 1.0 in format 212, the computed gain could turn
  the minimum into a missing sample, or raise ``IndexError`` because a sample
  was outside the range of the format.

**Return one value per sample from smooth**
  ``smooth`` in ``wfdb.processing.basic`` returned ``max(len(signal),
  window_size)`` values, so a window longer than the signal gave a result longer
  than the input. It now returns ``len(signal)`` values. The result is unchanged
  for a window of at most the signal length. ``correct_peaks`` no longer raises a
  ``ValueError`` when ``smooth_window_size`` exceeds the signal length.

**Split timestamped samples into segments**
  New ``split_segments`` finds where the segments of a multi-segment record
  start and end. It starts a new segment at a gap in the samples, at
  caller-supplied ``breaks``, at ``max_duration``, or when the channels that
  are present change, and can keep gaps up to ``max_gap`` in a segment as
  missing samples. Gaps are found from each sample's sequence number if given,
  which is more reliable, or otherwise from its timestamp. Each
  ``TimedSegment`` reports why it starts in ``reason`` (including ``"break"``
  for caller-supplied breaks) and, after a gap, the gap size in ``gap_frames``
  and ``gap_seconds``. ``split_segments`` and ``TimedSegment`` are
  provisional, and may change in a minor release.

**Read .tff files with several unused channels**
  ``rdtff`` stopped at the first unused channel in the header, so it missed
  the names of the channels after it and counted any other unused channels as
  signals. The samples were then assigned to the wrong channels.

**Keep comment annotations at time 0**
  ``read_annotations`` and ``rdann`` no longer drop comment annotations at
  time 0 that are not definitions. Following the WFDB specification, only
  the leading comments at time 0 with a subtype of 0 whose note starts with
  ``#`` or a type number are read as definitions; the first annotation that
  is not one ends them. For example, the comment that records the gqrs
  command line in ``sample-data/03700181.gqrsh`` and ``sample-data/100.qrs``
  is now returned. WFDB C also returns it in the first file. In the second
  it drops it, because it treats any comment at the start of a file as a
  definition (see the specification's differences from WFDB C).

**Read records whose signals have different skews**
  Reading a record in which two signals of one file had different nonzero skews
  raised ``ValueError: could not broadcast input array``.

**Write .wav files for records with a fractional sampling frequency**
  ``wfdb_to_wav`` raised ``struct.error`` for a record whose sampling
  frequency is not a whole number, such as ``sample-data/drive02`` (15.5 Hz).
  It now rounds the sampling frequency to the nearest whole number in the
  .wav file, as WFDB's ``mit2wav`` does, and the header written with
  ``write_header=True`` keeps the exact value. A sampling frequency that
  rounds to 0 Hz raises a ``ValueError``.

**Write readable .wav files for 8-bit records**
  ``wfdb_to_wav`` now declares 16 bits per sample for records with an ADC
  resolution of 8 bits or fewer, such as ``sample-data/3000003_0003``. It
  declared the ADC resolution but wrote 16-bit samples, so other programs read
  one byte per sample, and ``read_wav`` rejected the file.

**Fix wfdbtime for times of an hour or more**
  ``wfdbtime`` now splits times of an hour or more into hours, minutes and
  seconds. Previously, sample numbers and seconds of an hour or more raised an
  exception, ``'e'`` gave the wrong sample number and times for records of an
  hour or more, and absolute times gave the wrong elapsed time and stopped the
  arguments after them from being converted.

**Round wfdbtime times to the nearest sample**
  ``wfdbtime`` now rounds elapsed and absolute times to the nearest sample
  instead of truncating them, so 0.175 seconds at 360 Hz gives sample 63
  instead of 62.

**Fix wrheader for an unknown checksum**
  ``Record.wrheader`` no longer raises ``TypeError`` when a signal has no
  checksum but has a later field, such as a description, as a record read from
  a JSON header can. If the record holds its digital samples, the checksum is
  computed from them. Otherwise a classic header gets a checksum of 0, and a
  JSON header leaves it out.

**Reject record names, units, gains and comments that the WFDB specification does not allow**
  Writing a record or annotation file now rejects a record name that is
  longer than 50 characters, contains characters other than ASCII letters,
  digits, underscores and hyphens, or starts with a hyphen, as the WFDB
  specification requires. Segment names follow the same rule; before,
  any segment name was accepted. ``wrsamp`` and ``Record.wrsamp`` also
  reject empty units and ADC gains that are infinite or NaN, and comments
  that contain tabs or line breaks, which were previously written so that
  the rest of the comment became a separate, invalid header line. The
  error for an invalid record name passed to ``wrsamp`` is now a
  ``ValueError``.

**Write checksums, comments and annotation numbers as the WFDB specification gives them**
  Checksums are now written and computed as signed 16-bit integers (-32768
  to 32767), as the WFDB specification and WFDB C give them. ``wrsamp`` and
  ``Record.wrsamp`` previously wrote values from 0 to 65535, and a record
  that declares a checksum in that form is now rewritten with the signed
  form. Checksums that WFDB Python computes for a selected range of a
  record, such as ``rdrecord(..., sampfrom=...)``, are also signed. Both
  forms are equal modulo 65536, which is how WFDB C and WFDB Python compare
  them, so files written before still read without checksum errors.

  Comments are now written directly after the ``#``, as in ``#Age: 58``,
  rather than after ``# ``, so other software reads them without a leading
  space. Since readers now also keep any space after the ``#``, a comment
  reads back as it was written.

  ``wrann`` accepts annotation numbers (``num``) from -128 to 127, which the
  annotation file stores as signed 8-bit integers. It previously rejected
  negative numbers.

**Detect beats with xqrs_detect when samples are missing**
  ``xqrs_detect`` and ``XQRS`` returned no beats at all if one sample of the
  signal was missing (NaN), because the bandpass filter spread it to every
  sample. They now interpolate over missing samples before filtering, and don't
  look for beats in a gap.

**Reject an unrecognised format in ann2rr**
  ``processing.ann2rr`` read any value of ``format`` other than ``'s'``,
  ``'m'`` or ``'h'`` as a request for sample intervals, so a mistyped format
  returned samples without an error. It now raises a ``ValueError``. WFDB's
  ``ann2rr`` also accepts ``t``, which prints the time at the end of each
  interval rather than the interval itself; that is still not supported here,
  and is now reported rather than ignored.

**Fix ann2rr for annotation files without a sampling frequency**
  ``ann2rr`` now returns sample intervals for an annotation file with no
  header or time resolution, as WFDB's ``ann2rr`` does, instead of raising a
  ``TypeError``. Times in seconds, minutes or hours, and ``start_time`` and
  ``stop_time``, raise a ``ValueError`` that says the sampling frequency is
  missing.

**Reject events without an onset or with a negative onset or duration in csv2ann**
  ``csv2ann`` now raises a ``ValueError`` that gives the row. Such events used
  to be dropped, moved to sample 0 or given a negative sample. An empty description now gives an empty
  ``aux_note`` instead of ``nan``.

**Keep events without a duration in csv2ann**
  ``csv2ann`` no longer drops events whose duration is empty. They become
  single annotations, like events with a duration of 0.

**Use less memory to write format 212**
  Writing format 212 signal files now needs about a quarter of the extra
  memory, and is faster. The files are unchanged.

**Match WFDB C rounding and interval filtering in rr2ann**
  ``rr2ann`` now rounds halves up (``np.floor(x + 0.5)``) instead of to
  even, matching WFDB's ``rr2ann`` and the rest of ``wfdb.processing``.
  When ``as_time`` is ``False``, zero and negative intervals (and their
  symbols) are skipped rather than written as duplicate or earlier
  annotations. Plain sequences are also accepted as ``rr_array``.

**WFDB specification 2.0.0**
  WFDB Python follows version 2.0.0 of the WFDB specification, which adds JSON
  header files and ``.wfdb`` record archives, and its tests read every test
  record of that version.

Header parsing now rejects malformed content after record, signal, and segment fields.

Version 6.3.0 (Dec 2026)
------------------------

This release adds an ``annotations`` argument to the record writers, so that a
record and its annotations can be written together, including into one
``.wfdb`` archive. It fixes archives given by a relative path, the calibration
of flattened physical writes, and ``find_local_peaks`` with an empty signal.
The documentation now separates the API reference from the I/O guide.

**Write annotation files with a record**
  ``write_record``, ``Record.write``, ``RecordData.write`` and
  ``write_signals`` have a new ``annotations`` argument, a mapping of annotator
  names to ``Annotation`` objects, such as ``{"atr": annotation}``. The
  annotation files are written with the record, into the archive when the
  path ends in ``.wfdb``, so a record and its annotations can now be stored
  in one archive with these functions. Every annotation is checked before
  any file is written. Annotations that all lie outside the written record,
  such as those of a selection read without ``relative_samples=True``, raise
  ``ValueError``.

**Fix relative archive paths in the record writers**
  ``write_record``, ``Record.write``, ``RecordData.write`` and
  ``write_signals`` wrote an archive given by a relative path in a
  subdirectory with the same name: ``out/copy.wfdb`` was written to
  ``out/out/copy.wfdb``. It is now written to ``out/copy.wfdb``.

**Preserve per-channel calibration when writing flattened physical waveforms**
  A flattened variable-layout read keeps compatible source formats and calibration
  for its complete channels. Incomplete channels use the layout calibration when
  possible or derive their own calibration.

**Handle empty signals in find_local_peaks**
  ``find_local_peaks`` now returns an empty array for an empty signal.

**Separate the API reference from the I/O guide**
  The ``io`` page of the documentation is an API reference again, with a
  summary table at the start of each section, and the explanations and
  examples are in a new I/O guide. Every function and class on the ``io``,
  ``wfdb`` and ``processing`` pages now has a working permalink, such as
  ``io.html#wfdb.io.MultiRecord``, and ``MultiRecord.wrsamp`` is listed with
  the other methods of ``wfdb.io.MultiRecord``.

**Document writing multi-segment records to .wfdb archives**
  ``MultiRecord.wrsamp`` is now included in the API reference. Its
  documentation, and the section on ``.wfdb`` archives, now explain that an
  archive must be named after its record, that a relative ``wfdb_archive``
  path is relative to ``write_dir``, and how to add annotation files to the
  same archive, with examples.

Version 6.2.0 (Dec 2026)
------------------------

This release closes the remaining differences covered by the WFDB
specification's test records. Some reads now return different values for
format 0 signals, samples after a skewed record's declared length, omitted
calibration fields, and combined variable-layout digital records. See the
entries below before comparing these results with an earlier release.

**Read and write custom annotation types without descriptions**
  ``read_annotations`` and ``rdann`` now accept custom type definitions that
  give only a numeric code and mnemonic. A missing description is ``None``
  and remains absent when the annotation is written again. Malformed
  definition lines raise a ``ValueError`` naming the line.

**Write physical multi-segment reads with differing calibrations**
  ``write_record`` and ``RecordData.write`` now derive a complete calibration
  when a flattened physical read retains a baseline but has no single gain
  across its source segments. An explicit ``formats=`` choice is now respected
  when deriving that calibration.

**Close the base counter in multi-segment headers**
  ``MultiRecord.wrsamp`` now writes the closing parenthesis after a base
  counter in the record line, matching the single-segment writer.

**Read stored samples past a skewed record's declared length**
  Aligned reads now use complete frames that exist after the header's
  declared length, up to the skew needed by the selected signals. Only
  samples absent from the signal file are marked missing.

**Report uncalibrated gains and default ADC resolution in modern metadata**
  ``read_header``, ``RecordData.metadata``, and
  ``SegmentedRecordData.metadata`` now report ``adc_gain=None`` for an
  omitted or zero gain, and the WFDB specification's default ADC resolution
  for an omitted or zero value. Physical conversion still uses gain 200.
  Writing an uncalibrated ``RecordData`` keeps the signal uncalibrated.
  Legacy record fields are unchanged.

**Rescale combined variable-layout digital reads**
  Modern combined digital reads now return values rescaled to the layout
  header's gain and baseline, using WFDB's round-half-up rule. Missing samples
  remain masked. Reads warn when rescaling loses precision and raise if a
  result cannot fit the requested digital resolution. Legacy
  ``rdrecord(..., physical=False, m2s=True)`` still rejects conflicting
  calibrations, now with a descriptive ``ValueError``.

**Read missing format 0 signals**
  ``read_record`` and ``read_segments`` now return fully masked digital
  values or ``NaN`` physical values for format 0 signals. Legacy physical
  reads also return ``NaN``; legacy digital reads raise a clear ``ValueError``
  pointing to ``read_record(..., kind="digital")``. Other signals in the
  record remain readable.

Version 6.1.0 (Dec 2026)
------------------------

**Plot a segmented record in one figure**
  ``SegmentedRecordData.plot()`` plots loaded segments on their master-record
  timeline without rereading them. Segment boundaries are marked, ``~`` gaps
  are shaded, and expanded channels use their own samples-per-frame positions.

**Describe and edit the selected master view of segmented reads**
  ``SegmentedRecordData.metadata`` now describes the selected master frames,
  channels, start time, and loaded signal kind and layout separately from
  ``source_header``. ``with_segment`` validates a replacement data segment,
  and ``shift_time`` moves the selected master and stated segment times
  together without changing source provenance. Segmented reads pickled by
  5.18.0 or 6.0.0 remain usable after loading.

**Write selected multi-segment records**
  New ``write_segments`` and ``SegmentedRecordData.write`` write fixed- and
  variable-layout records from loaded segments without a legacy
  ``MultiRecord``. They preserve boundaries and ``~`` gaps, generate distinct
  destination segment names, and stage files before replacing local output.
  A real segment with no selected channels becomes a ``~`` gap of the same
  length, so its original name and header are not included in the new record.
  Segment and layout headers take their start times, including dates, from
  the selected master. ``formats`` chooses a writable storage format for
  every channel, or one per selected channel in master order. A fixed-layout
  selection containing only gaps is rejected, because no data segment would
  define its channels.

Version 6.0.0 (Dec 2026)
------------------------

This major release makes ``read_record`` the single modern reader for a
combined record. It now returns ``RecordData`` with editable signal arrays,
fixed metadata, and source provenance, instead of a mutable ``Record`` or
``MultiRecord``. Use ``rdrecord`` when the legacy mutable objects are needed,
and ``read_segments`` when segment boundaries must be retained. The modern
``read_signals`` function and public ``SignalRead`` aliases are removed. The
legacy API remains available. See :doc:`migration` for replacement calls and
field names. ``RecordData.plot(...)`` now plots this result directly, with
optional annotations.

Header reading now preserves Unicode and comment text across local, remote,
and archive sources. Some previously decoded text can therefore change;
signal values and file formats are unchanged by the API switch.

**Make read_record return RecordData in 6.0**
  ``read_record`` now returns a ``RecordData`` with one selected signal form,
  fixed metadata, editable arrays, and source provenance. Use ``read_segments``
  for uncombined segments. ``read_signals`` and the public ``SignalRead``
  aliases are removed; ``wfdb.io.signal_values.SignalRead`` remains for old
  pickles. Errors for removed names and the old ``combine_segments`` argument
  name their replacements. The mutable ``Record`` and ``MultiRecord`` remain
  available through ``rdrecord``. See the migration guide for code changes.

**Plot RecordData directly**
  ``RecordData.plot(...)`` now plots selected physical or digital values and
  optional annotations without converting to a legacy ``Record``. The existing
  ``plot_wfdb`` function also accepts ``RecordData``. Masked digital samples
  appear as gaps, including for format 8. Channel labels retain their unit
  separator when annotations name additional channels.

**Preserve Unicode and comment text in WFDB headers**
  Header reads now decode each whole file as UTF-8, falling back to Latin-1
  when the bytes are not valid UTF-8. Local, cloud, PhysioNet, and ``.wfdb``
  archive sources use the same rule instead of silently dropping bytes or
  interpreting UTF-8 as Latin-1. A Latin-1 source written again uses UTF-8.
  Comments now retain leading and trailing spaces and ``#`` characters after
  the comment marker. ``RecordData.with_channels`` and ``with_comments``
  accept printable Unicode and comments with edge spaces or ``#``. Existing
  code reading non-ASCII headers or comments may now receive different text.

Version 5.18.0 (Dec 2026)
-------------------------

This release adds validated edits to ``RecordData``, a segment-preserving
``read_segments`` reader, and support for passing ``RecordData`` to
``write_record``. ``read_signals`` now returns the same class under its
``RecordData`` name; ``SignalRead`` is a deprecated alias. The newer
``read_record`` still returns mutable ``Record`` or ``MultiRecord`` in 5.x.

Selected-record writes now derive initial values and signed checksums from
the encoded samples, so some headers change while signal data bytes remain
the same. Format-8 partial reads now reconstruct samples from preceding
differences, correcting values returned by earlier releases. See
:doc:`migration` for examples of the new edit methods and writer pair.

**Leave Record feature counts unchanged when an empty signal fails**
  ``Record.set_d_features`` no longer changes ``sig_len`` or ``n_sig`` before
  raising on an empty digital signal.

**Report missing channel names on empty headers**
  ``read_signals`` now gives a clear ``ValueError`` when
  ``missing_channels="ignore"`` selects no channel from a header with no
  signal lines, instead of raising an internal ``TypeError``.

**Read fixed-layout records with empty segments**
  ``read_signals`` now returns missing samples for ``~`` gaps in fixed-layout
  multi-segment records, including windows entirely inside a gap. A record
  containing only gaps raises a clear ``ValueError`` because it has no signal
  header to define its channels.

**Choose calibration when writing physical RecordData**
  ``RecordData.write`` and ``write_record`` now accept paired ``adc_gain`` and
  ``baseline`` options for physical ``RecordData``. The options are validated
  before files are created and leave the loaded data unchanged. Explicit
  calibration and format changes that recode missing samples regenerate
  sample-dependent header fields, including initial values and checksums.

**Read multi-segment records without combining them**
  New ``read_segments`` returns a ``SegmentedRecordData`` with the master and
  channel-defining headers plus ordered, clipped segment entries. Real
  segments contain ``RecordData`` values with only their present selected
  channels; ``~`` gaps have ``data=None``. The selected segments are loaded
  eagerly, and data segments with selected channels can be written on their
  own.

**Clarify multi-segment read errors**
  ``read_signals`` now raises ``ValueError`` when a variable-layout selection
  has no channels in the requested range. Previously a uniform read printed a
  message and returned an empty result, while an expanded read raised
  ``IndexError``. It also identifies the channel and differing field when
  segment calibration or storage fields prevent a combined digital read.

**Use modern range names in multi-segment signal-read errors**
  ``read_signals`` now reports ``start`` and ``stop`` when a multi-segment
  selection is out of bounds. ``read_signals`` and ``read_record`` also use
  accurate record-length wording consistent with ``read_segments``.

**Edit digital calibration with an explicit meaning**
  ``RecordData.with_calibration(adc_gain=..., baseline=..., mode=...)`` now
  validates a complete per-channel calibration. ``mode="reinterpret"`` keeps
  the digital samples; ``mode="rescale"`` adjusts them using the existing ADC
  rounding rule to preserve physical values as closely as possible. Rescaling
  rejects unknown current calibration and values outside the target format's
  valid range. Physical values continue to choose calibration when written.

**Select and replace loaded RecordData values**
  ``RecordData.select`` copies a frame and channel selection from the current
  arrays, preserving source provenance. ``RecordData.with_values`` validates
  replacement arrays of the same kind and layout, including an explicit
  missing-sample policy for plain digital arrays. Both return independent
  results. ``select`` recomputes sample-dependent header fields when the
  selected data has enough calibration information. Writing a result of
  either edit method derives initial values and checksums from the values
  being saved.

**Edit RecordData channel labels and comments**
  ``RecordData.with_channels(names=..., units=...)`` and
  ``RecordData.with_comments(...)`` return independent results with validated
  printable ASCII header text. Comments cannot begin or end with spaces or
  ``#`` because the current reader strips them. Names may contain internal
  spaces; uniqueness is checked only when names are supplied, so unit
  corrections work on records with duplicate source names. The selected view
  changes while source provenance stays unchanged. Changing units corrects the
  label without rescaling samples or changing calibration.

**Name selected signal records RecordData**
  ``read_signals`` now returns a ``RecordData`` object. ``SignalRead`` remains
  a deprecated alias for the same class in this release; accessing the alias
  through ``wfdb`` or ``wfdb.io`` warns, while reading records does not. Old
  pickles still load through their historical class path, and new pickles
  store the ``RecordData`` class name.

**Shift the selected start time of RecordData**
  ``RecordData.shift_time(datetime.timedelta(...))`` returns an independent
  result with a shifted start date and time. Complete timestamps move
  together, time-only values wrap within the day, and date-only values accept
  whole-day shifts and gain midnight so they can be written. The source
  header retains its original timestamp; writing uses the shifted selected
  timestamp. Comments, annotations, and counter fields are unchanged.

**Write accurate initial values and checksums from RecordData**
  ``RecordData.write`` and ``write_record(path, RecordData)`` now derive
  ``init_value`` and ``checksum`` from the encoded samples on every write.
  This corrects stale source declarations after frame smoothing or skew
  alignment. Derived checksums use WFDB's signed 16-bit form. Headers that
  omitted ADC fields may gain ``adc_res`` and ``adc_zero`` when the derived
  declarations require them. Signal data bytes are unchanged. The mutable
  ``Record`` writer keeps its existing behavior.

**Keep source provenance when pickling signal reads**
  Pickling and restoring a ``RecordData`` now preserves its source header and
  selected frame and channel coordinates for single- and multi-segment reads.

**Fill required ADC fields when writing derived signal declarations**
  Writing a selected or edited record whose source header omits ``adc_res``
  or ``adc_zero`` now fills those fields when a derived initial value or
  checksum requires them on the output signal line. This also fixes legacy
  partial writes of such records.

**Write RecordData with write_record**
  ``write_record(path, data)`` now accepts ``RecordData`` and produces the
  same files as ``data.write(path)``. Both forms accept ``signal_alignment``
  and ``formats`` for this type. ``kind`` and ``layout`` continue to select
  loaded forms only for mutable ``Record`` objects. Existing ``Record``
  writing behavior is unchanged.

**Read gaps in format 8 signals**
  ``read_signals`` now represents gaps in format 8 multi-segment records with
  masked digital samples or physical NaNs. Conversions preserve those gaps.
  Physical-to-digital conversion also works for format 8 reads without gaps.
  The legacy ``Record.adc()`` method now also works for format 8 records
  without gaps.
  Legacy ADC conversion now raises a clear ``ValueError`` for a format 8 NaN.
  A masked format 8 digital read cannot be projected to a legacy ``Record``
  because format 8 has no missing-sample marker. Writing such a read requires
  a writable target format with a marker, such as ``formats="16"``.

**Read skewed format-8 signals to the record end**
  Aligned ``read_signals`` values now identify the unavailable tail of a
  skewed format-8 signal with a digital mask or physical NaNs. This also
  works in expanded and multi-segment reads. Legacy ``rdrecord`` returns
  physical NaNs, or raises a clear ``ValueError`` for digital values because
  format 8 has no digital missing-sample marker; ``ignore_skew=True`` can
  read the raw values.

  Expanded reads of skewed signals with more than one sample per frame
  previously returned some samples beyond the end of the signal as zero
  instead of missing. Every sample of each missing frame is now marked, in
  ``rdrecord`` as well as the modern readers, for all signal formats.

**Correct partial reads of format-8 signals**
  Windowed reads beginning after frame zero now include preceding stored
  differences when reconstructing format-8 samples. This fixes incorrect
  values in ``read_signals``, ``read_record``, ``rdrecord``, and multi-segment
  reads. These windowed values now differ from earlier wfdb-python releases
  and the WFDB C ``rdsamp``, which restarts from the header's initial value
  when seeking into format 8. A late window must process all preceding bytes;
  this uses bounded memory but can take about as long as a full read.

Version 5.17.0 (Dec 2026)
-------------------------

This release adds ``write_signals`` for saving arrays as WFDB records. The
modern writers now reject unencodable samples before creating output files.
Code that catches ``IndexError`` from ``write_record`` for those samples should
catch ``ValueError`` instead. On Windows, new local header files use LF line
endings, matching headers stored in ``.wfdb`` archives.

**Write header files with the same line endings on every platform**
  Header files written to a folder now end each line with ``\n`` on Windows
  too, matching headers written into ``.wfdb`` archives and on other
  platforms. Previously they used ``\r\n`` on Windows. Both endings are still
  accepted when reading.

**Reject unencodable signal values before creating output files**
  ``write_record``, ``SignalRead.write``, and ``write_signals`` now check
  calibrated physical samples and digital format ranges before writing a
  header or data file. Invalid values raise ``ValueError`` without leaving a
  partial record; ``write_record`` previously raised ``IndexError`` after
  creating a header. Digital ``Record`` values equal to a format's reserved
  missing marker remain writable as missing samples.

**Make SignalRead.write slightly faster**
  ``SignalRead.write()`` no longer copies the loaded signal arrays before
  writing. Encoding still creates converted values when needed; the read
  result and written output remain unchanged.

**Write new records directly from signal arrays**
  Add ``write_signals`` for physical or digital arrays, with explicit value
  kind and storage format. Digital masked arrays preserve missing samples;
  plain digital arrays require an explicit no-missing declaration.
  ``SignalRead.write`` now rejects physical values that convert to a format's
  missing-sample marker or fall outside its valid range before creating files,
  instead of silently writing a gap or raising ``IndexError``.

Version 5.16.0 (Dec 2026)
-------------------------

This release makes missing digital samples explicit in the newer read APIs.
With ``read_signals(kind="digital", layout="uniform")``, ``signals.values``
is now a NumPy masked array; expanded layout has one masked array per channel.
Use ``np.ma.getmaskarray(values)`` to find gaps instead of comparing values
with a format-specific marker. ``iter_dataframes(kind="digital")`` now uses
pandas nullable integer columns with ``pd.NA`` for gaps; use ``pd.isna`` to
find them. These return-type changes may require updates to code using these
newer APIs. Legacy ``rdrecord`` and ``Record.to_dataframe()`` keep their
integer marker behavior. See :doc:`migration` for examples and details.

**Expose missing digital samples in read_signals**
  ``read_signals(kind="digital")`` now returns NumPy masked arrays, including
  when no samples are missing. Masks are built from each source segment, so
  flattened reads preserve gaps across formats. ``SignalRead.write`` preserves
  masked gaps, validates target formats and sample values before creating files,
  and requires ``formats=`` when a channel's source format is ambiguous.
  ``to_physical`` uses the mask to identify gaps, so an unmasked value equal to
  a digital missing marker remains a numeric physical value.

**Show missing digital samples in DataFrames**
  ``iter_dataframes(kind="digital")`` now returns pandas nullable integer
  columns with ``pd.NA`` for gaps, including across segment boundaries and
  format changes.

**Accept NumPy numeric scalars in record and annotation fields**
  Record header validation and annotation sampling frequencies now accept all
  NumPy integer and floating scalar types, including unsigned integers and
  lower-precision floats.

**Build DataFrames for records dated outside 1677 to 2262**
  ``Record.to_dataframe()`` and ``iter_dataframes`` no longer fail for records
  whose sample times fall outside pandas' nanosecond range, such as shifted
  dates in de-identified datasets. Their index uses microsecond resolution,
  the same for every chunk of a record; other records keep nanosecond indexes.

**Point overwrite warnings to the write call**
  Warnings about replacing another record's signal file now identify the
  user's write call. Filters scoped to the ``wfdb`` module no longer suppress
  these warnings, because they are attributed to the caller's module.

Version 5.15.0 (Dec 2026)
-------------------------

This release refines the recently introduced record APIs and adds remote
record checking. When upgrading from 5.14.0, update calls to the newer APIs
as follows. Legacy readers and ``wrsamp`` keep their existing arguments.

.. list-table:: Changes to newer API calls since 5.14.0
   :header-rows: 1
   :widths: 45 55

   * - Earlier call
     - 5.15.0 call
   * - ``read_record(path)``
     - Choose ``layout="uniform"`` or ``layout="expanded"`` explicitly.
   * - ``read_record`` or ``read_signals`` with ``ignore_skew=True``
     - Use ``signal_alignment="raw"``; ``"aligned"`` remains the default.
   * - ``pn_dir`` on a newer reader
     - Pass a complete ``physionet://`` URI or HTTP URL in ``path``.
   * - Write a record with nonzero skew without an alignment choice
     - Pass ``signal_alignment="aligned"`` or ``"raw"`` to
       ``write_record``, ``Record.write``, or ``SignalRead.write``.
   * - ``iter_dataframes`` with ``sampfrom``, ``sampto``, ``physical``,
       ``ignore_skew``, or ``return_res``
     - Use ``start``, ``stop``, ``kind``, ``signal_alignment``, or
       ``resolution`` respectively. Pass a complete URI instead of
       ``pn_dir``.

**Validate channel lists before header defaults**
  Validate per-channel lists before calculating record header defaults. Invalid
  lists now give a clear type or channel-count error without leaving the record
  partially defaulted; valid headers retain their existing output.

**Check remote records**
  ``check_record`` and ``wfdb check`` now accept remote record and ``.wfdb``
  archive URIs, including PhysioNet and cloud storage URIs. HTTP checks
  distinguish missing files from access and server failures.

**Choose alignment for replacement signal values**
  Add a per-write ``signal_alignment`` option to ``write_record`` and
  ``Record.write``. A caller can write replacement raw
  values with source skew or already aligned values without changing the input
  record's skew state.

**Report invalid ADC fields in a stable order**
  Signal header fields are validated in specification order, so a record with
  several invalid ADC fields reports the same first error on every run.

**Group current channel metadata**
  Add ``Record.metadata.channels``, a fresh immutable grouping of each channel's
  logical metadata and current storage fields. The existing mutable Record
  attributes remain authoritative; source provenance remains in
  ``source_header``. Skew is excluded from the grouped storage view because
  legacy ``Record.skew`` does not identify whether loaded values are aligned.

**Report channel-count mismatches clearly**
  Give clear channel-count errors for mismatched per-channel header fields instead
  of an index error. Uniform ``wrheader`` calls also ignore an unused
  ``samps_per_frame`` field, as they do when that field is well formed.

**Reject strings as channel lists in record metadata**
  ``Record.metadata.signals`` now returns ``None`` when a per-channel field
  is a string, instead of treating its characters as separate channels.

**Use modern arguments for iter_dataframes**
  ``iter_dataframes`` now uses ``path``, ``start``, ``stop``, ``kind``,
  ``signal_alignment``, and ``resolution``. Use a complete ``physionet://``
  URI instead of ``pn_dir``. DataFrames remain uniform, averaging channels
  with multiple samples per frame. Channel-name selection uses the same
  missing-name policy as ``read_record``.

**Reject incomplete raw skew windows**
  Reject writing a shortened ``ignore_skew=True`` read with nonzero skew when
  the selected arrays lack tail samples needed to preserve aligned values.
  The check runs before creating files and applies to both record write APIs.

**Use the same alignment vocabulary for reading and writing**
  ``read_record`` and ``read_signals`` now accept
  ``signal_alignment="aligned"`` (the default) or ``"raw"`` in place of
  ``ignore_skew``. This changes their recently released signatures; legacy
  ``rdrecord`` retains ``ignore_skew``. The names match the alignment
  choices on ``write_record`` and ``Record.write``.

**Reject new skew on already aligned signal values**
  Writing a record whose source skew was applied during reading now rejects
  newly assigned nonzero skew before creating files. Clearing or retaining
  the source skew still writes aligned values without skew in the header,
  including after manually removing channels with no remaining skew.

**Require complete paths in newer readers**
  ``read_header``, ``read_multi_segment_headers``, ``read_record``,
  ``read_signals``, and ``read_annotations`` no longer accept ``pn_dir``.
  Pass a ``physionet://`` URI or complete HTTP URL instead. This changes
  recently released API signatures; legacy readers retain ``pn_dir`` and
  its migration warning.

**Require explicit alignment when writing skewed signals**
  ``write_record``, ``Record.write``, and ``SignalRead.write`` now require
  ``signal_alignment="aligned"`` or ``"raw"`` when any channel has nonzero
  skew. This changes the implicit write behavior introduced in 5.14.0 and
  prevents silent corruption after signal arrays are edited. ``wrsamp``
  retains its legacy behavior.

**Require a layout in read_record**
  ``read_record`` now requires ``layout="uniform"`` or ``layout="expanded"``,
  matching ``read_signals``. Uniform layout averages multiple samples within
  a frame. This changes behavior available since 5.14.0; ``rdrecord`` keeps
  its default.

**Reject changed skew after a raw read**
  Reject a changed nonzero skew after reading with ``ignore_skew=True``. Such a
  write could previously produce a record without the samples needed for its
  declared skew. Replacement signal arrays are assumed to retain the loaded
  values' alignment, so filtering and trimming continue to work.
  Manually selected channel subsets can keep source skew in its original order.

**Use one channel snapshot for headers and data**
  Validate and encode signal files using the same channel-field snapshot used
  for their header, so an intervening metadata edit cannot change the data
  format independently of the written header.

**Keep channel metadata aligned while writing records**
  ``write_record`` validates and captures per-channel metadata before writing.
  Per-channel fields may now be supplied as aligned tuples or NumPy arrays.
  Expanded writes now use the default of one sample per frame when an entry
  in ``samps_per_frame`` is omitted.

Version 5.14.0 (Dec 2026)
-------------------------

This release adds remote reading for ``.wfdb`` archives, including selected
signal windows, headers, annotations, and multi-segment records. It also
clarifies how segment descriptions relate the source header to selected and
combined record views.

**Read remote WFDB archives**
  Read ``.wfdb`` archives from HTTP URLs, supported cloud URIs, and
  ``physionet://`` URIs, including selected signal windows and annotations.
  HTTP servers must support byte-range requests.

**Clarify multi-segment read views**
  Document how source-header segment references, preserved segment views,
  and combined-record source segments relate to selected frame ranges, gaps,
  and layout headers.

Version 5.13.0 (Dec 2026)
-------------------------

This release adds a header-only way to inspect channels across record forms,
clearer segment views for multi-segment records, and a migration guide for the
newer API. Several legacy function names now emit ``DeprecationWarning`` while
continuing to work. Names without a complete replacement remain available
without that warning.

**Deprecate the legacy function names**
  ``rdrecord``, ``rdsamp``, ``rdann``, ``Record.wrsamp``, ``Annotation.wrann``,
  ``dl_database``, ``get_record_list``, ``get_dbs``, ``show_ann_labels``,
  ``show_ann_classes`` and ``processing.Comparitor`` now emit a
  ``DeprecationWarning`` that names the newer function to use. They keep
  working and will be removed in a future major release. Calls made by
  WFDB-Python itself do not warn. Names whose replacement does not yet cover
  every use (``rdheader``, the module-level ``wrsamp`` and ``wrann``,
  ``mrgann``, ``dl_files`` and ``MultiRecord.wrsamp``) do not warn, and nor do
  the legacy attribute and argument names. See the migration guide.

**Add a guide for migrating from the legacy API**
  A new documentation page maps the legacy function, argument and attribute
  names to the newer ones, shows how to replace ``pn_dir`` with explicit
  paths, and lists the behaviour differences that matter when switching.

**Read channel-defining headers with one function**
  ``read_channel_header(path)`` returns an immutable channel-defining header
  for single- and multi-segment records without loading samples. It uses the
  layout header for variable layout and the first non-gap segment for fixed
  layout, and returns ``None`` when all segments are gaps. This gives
  header-only callers one way to inspect signal names, units, and samples per
  frame across both record forms.

**Inspect preserved multi-segment records without interpreting empty entries**
  ``MultiRecord.segment_views`` now gives each segment's kind, name, index,
  and frame range in the returned view. It distinguishes layout headers, gaps,
  and data segments even when ``MultiRecord.segments`` contains ``None``.
  Combined records' ``source_segments`` also expose ``kind`` and ``n_frames``.

Version 5.12.0 (Dec 2026)
-------------------------

This release adds clearer names for record, annotation, and processing APIs,
exposes source provenance, and supports explicit HTTP paths and local record
search. It also matches WFDB C rounding for smoothed multi-frequency signals
and improves XQRS learning at high sample rates. Existing names remain
available; remote reads using ``pn_dir`` now emit a ``FutureWarning`` with an
explicit path.

**Find local records in an explicit search path**
  ``find_record`` returns the first local record stem or archive found in an
  ordered list of directories. ``wfdb_search_path`` reads simple local
  directories from the ``WFDB`` environment variable when called explicitly.
  Existing readers keep using only the path they are given.

**Add readable annotation field aliases**
  ``Annotation`` now exposes ``sample_indices``, ``symbols``, ``subtypes``,
  ``channels``, ``numbers``, ``notes``, ``label_codes``, ``descriptions``, and
  ``n_annotations`` alongside the existing field names. The constructor
  accepts the new per-annotation names. Each value alias shares its stored
  value with the existing name; ``n_annotations`` is a read-only count of
  sample positions. Assignments through new names validate the field; direct
  assignments through existing names keep their behavior.

**Check multi-segment channel counts**
  ``wfdb check``, ``check_record``, and ``check_dataset`` now report when a
  multi-segment master header declares a different number of channels from
  its fixed-layout segments or variable-layout header.

**Refresh the demo notebook**
  The demo notebook now runs through bundled examples without network access,
  uses the current reading and writing APIs, and writes copies only to a
  temporary directory. Saved outputs and obsolete examples have been removed.

**Warn about remote reads using pn_dir**
  Passing ``pn_dir`` to WFDB readers now emits a ``FutureWarning`` with an
  explicit URI to use instead when one can be formed. The existing calls keep
  working. Use ``physionet://`` for PhysioNet or a full HTTP URL for a custom
  server.

**Round smoothed frames to the nearest sample**
  Uniform reads of multi-frequency records now match WFDB C low-resolution
  mode: digital frame averages are rounded to the nearest integer, with exact
  ties rounded up, instead of truncated toward zero. This also changes
  physical reads derived from those digital values by up to one ADC unit.

**Clarify remote paths and record round trips**
  The I/O guide now shows explicit HTTP URLs for custom servers and a
  ``read_record`` to ``write_record`` round trip, including its limits.

**Read records from explicit HTTP URLs**
  Read WFDB records, headers, signals, and annotations from explicit HTTP or
  HTTPS URLs. This gives custom servers a single-path alternative to
  ``set_db_index_url`` and ``pn_dir`` without changing the legacy calls.

**Validate channel counts before legacy record writes**
  ``Record.wrsamp`` now reports mismatches between its selected signal array,
  ``n_sig``, and retained per-channel header fields before conversion or file
  creation. This replaces NumPy broadcasting errors for sliced arrays with a
  message identifying the fields that need updating. Some mismatches that
  previously raised ``IndexError`` now raise ``ValueError``. An unset ``n_sig``
  also raises a clear ``ValueError`` instead of a later ``TypeError``.

**List PhysioNet databases with their versions**
  ``list_databases()`` lists the databases published on PhysioNet as
  ``PublishedProject`` objects from the ``physionet`` package, with each
  database's slug, version, title, and access policy. Pass
  ``all_versions=True`` to list every version. ``get_dbs()`` keeps returning
  ``[slug, title]`` pairs. WFDB-Python now requires ``physionet`` 0.11.0 or
  newer.

**Fix mrgann paths containing dots**
  ``mrgann`` now accepts annotation paths with dots in directory or URI
  components, as well as ``pathlib.Path`` inputs and output paths.

**Add readable processing argument names**
  Processing functions and QRS detectors that take ``sig`` now also accept
  ``signal``. ``correct_peaks`` and ``shift_peaks`` accept ``peak_indices``;
  ``compute_hr`` accepts ``qrs_indices`` and ``n_samples``; ``calc_rr`` accepts
  ``qrs_locations``; ``bxb`` accepts ``n_frames``; and ``gqrs_detect`` accepts
  ``digital_signal``. ``XQRS.signal`` and ``XQRS.qrs_indices`` alias its input
  signal and detected indices. Existing positional calls and keywords keep
  working without warnings.

**Add the correctly spelled annotation comparator**
  ``processing.Comparator`` is the class used by
  ``processing.compare_annotations``. The existing ``processing.Comparitor``
  name remains an alias to the same class.

**Add a readable record format alias**
  ``Record`` now exposes ``formats`` as a mutable alias for the per-channel
  ``fmt`` list and accepts it as a constructor keyword. Both names share the
  same list, including after reads, copies, and writes. The new spelling
  accepts known WFDB format codes; direct ``fmt`` assignment keeps its
  existing behavior.

**Add a readable frame count alias on records**
  ``Record`` and ``MultiRecord`` now expose ``n_frames`` as a mutable alias for
  ``sig_len``. It counts base sample frames, including when expanded channels
  contain more samples. Their constructors accept either spelling. Assignment
  through the new name requires a non-negative integer or ``None``; direct
  ``sig_len`` assignment keeps its legacy behavior.
  ``write_record`` and ``Record.write`` now reject a declared frame count
  that disagrees with the selected signal values before writing files.

**Add a readable samples-per-frame alias**
  ``Record`` now exposes ``samples_per_frame`` as a mutable alias for
  ``samps_per_frame`` and accepts it as a constructor keyword. The two names
  share one list. The new spelling accepts ``None`` or a list of positive
  integers; direct ``samps_per_frame`` assignment keeps its legacy behavior.
  Expanded writes now report a clear error for invalid in-place edits to this
  list. A uniform read can retain the source frame layout in the list even
  though its loaded array has one value per frame.

**Add a readable signal count alias on records**
  ``Record`` and ``MultiRecord`` now expose ``n_signals`` as a mutable alias
  for the declared ``n_sig`` count. Their constructors accept either spelling.
  The new spelling requires a non-negative integer or ``None``; the existing
  ``n_sig`` assignment remains unchanged. ``MultiRecord.wrsamp`` now rejects
  a master channel count that disagrees with its fixed-layout segments or
  variable-layout header before writing files.

**Add a readable signal names alias on records**
  ``Record`` and ``MultiRecord`` now expose a mutable ``signal_names`` alias
  for ``sig_name``. Their constructors also accept the new keyword. Both
  spellings use the same underlying list, and the existing name continues
  to work without warnings.

**Add readable aliases for loaded signal arrays**
  Add readable ``Record`` aliases for the four loaded signal arrays:
  ``physical_signals``, ``digital_signals``, ``expanded_physical_signals``, and
  ``expanded_digital_signals``. The existing names and behavior remain available.

**Expose source provenance on loaded records**
  ``Record``, ``MultiRecord``, and ``SignalRead`` now provide read-only
  ``source_header``, ``source_signal_header``, and ``source_selection`` views
  after a signal read. These describe the original header, the header defining
  channel indices, and the selected source frame and channel coordinates.
  Copies retain them, while in-memory and unpickled records return ``None``.

**Validate channel counts before writing records**
  ``write_record`` and ``Record.write`` now reject mismatches between a stated
  ``n_sig``, the selected signal array, and retained per-channel header fields
  before writing any files. The error lists every mismatched field and suggests
  ``read_record(..., channels=[...])`` for a subset. An unset ``n_sig`` is
  inferred from the selected array on the writer's copy.

**Improve XQRS learning at high sampling rates**
  XQRS now scales its calibration wavelets with the expected QRS duration
  and retries with a broader wavelet when needed. This improves learning
  from 1000 Hz ECG signals without changing the public API.

Version 5.11.0 (Nov 2026)
-------------------------

This release settles several provisional API names. ``read_signal_values``
has been replaced by ``read_signals`` and is no longer exported. It adds
record-specific download and annotation helper names, improves annotation
writing and merging, and makes modern record readers stricter about paths and
channel selections.
The legacy record and annotation APIs remain available.

**Add readable names for annotation tables**
  ``show_annotation_labels`` and ``show_annotation_classes`` are available
  alongside ``show_ann_labels`` and ``show_ann_classes`` with the same behavior.

**Clear errors for invalid annotation writer inputs**
  ``write_annotations``, ``Annotation.write``, and ``wrann`` now report
  invalid inputs with plain messages. A non-empty annotation without a label
  field raises ``ValueError`` instead of a bare ``Exception``, and a field of
  the wrong type raises ``TypeError`` naming what the field should be. A
  ``sample``, ``label_store``, ``subtype``, ``chan``, or ``num`` array that is
  not one-dimensional or has a non-numeric type is now rejected with a clear
  ``TypeError`` instead of failing inside NumPy. Values in these fields must
  be whole numbers: fractions, NaN, and infinity raise ``ValueError`` instead
  of being truncated when written, as ``sample`` already did. Sample numbers
  must be below 2**53: larger values previously wrapped around (an unsigned
  ``2**63`` was read back as 0) or made the writer stall. Decreasing unsigned
  sample numbers are now rejected, and long gaps between annotations are
  written faster.

**Add record-specific download names**
  ``download_records`` and ``list_records`` make the WFDB-specific scope of
  these operations explicit. ``download_records`` includes annotations only
  when requested and returns the selected file paths. ``list_records`` expands
  nested ``RECORDS`` folders.
  The existing ``dl_database`` and ``get_record_list`` names continue to work.

**Write annotation files with no events**

  ``write_annotations`` and ``Annotation.write`` now accept an empty annotation,
  including an empty result from ``merge_annotations``. The file can retain its
  sampling frequency and custom label definitions. The shared legacy
  ``Annotation.wrann`` writer accepts empty annotations too.

**Add in-memory annotation merging**
  ``merge_annotations`` combines two ``Annotation`` objects without parsing
  paths or writing a file. It supports an optional sample range and returns
  a new ``Annotation`` that can be saved with ``write``.

**Make modern record reads less ambiguous**

  ``read_record``, ``read_signals``, ``read_header``, and
  ``read_multi_segment_headers`` now accept complete ``.hea`` filenames as well
  as record stems. ``read_record`` and ``read_signals`` now reject calls
  that supply both ``channels`` and ``channel_names`` instead of silently
  ignoring ``channels``. The legacy ``rdrecord`` behavior is unchanged.

**Add a readable signal reader**

  The provisional ``read_signal_values`` API introduced in 5.9.0 has been
  renamed to ``read_signals``; the old name is no longer exported. It requires
  an explicit ``layout`` choice and returns a ``SignalRead`` containing one
  signal representation, logical metadata, and source segment provenance.
  Legacy ``rdsamp`` keeps returning its array and fields dictionary.

**Report unknown channel names in modern record readers**

  ``read_record`` and ``read_signals`` now raise ``ValueError`` when a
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

**Add path-first write methods for records and annotations**
  ``Record.write(path, ...)`` and ``Annotation.write(path, ...)`` use the
  corresponding ``write_record`` and ``write_annotations`` functions. The
  existing ``wrsamp`` and ``wrann`` methods retain their behavior.

Version 5.10.0 (Nov 2026)
-------------------------

This release adds path-first record and annotation readers and writers with
clearer argument names. The legacy APIs continue to work. It also fixes
physical signal calibration and reports unsupported digital read resolutions
with ``ValueError``.

**Raise ValueError for an unsupported digital read resolution**
  ``read_record``, ``read_signal_values``, and ``rdrecord`` now raise
  ``ValueError`` when the requested digital dtype is too narrow for the
  signal's source dtype.

**Fix automatic calibration of physical signals**
  ``wrsamp`` and ``write_record`` now ignore missing samples when estimating
  signal resolution and calculate gain and baseline for expanded physical
  signals. Records containing either case can be written without supplying
  calibration values explicitly.

**Add a readable annotation reader**
  ``read_annotations`` accepts an annotation filename or a record stem or
  archive with an ``annotator`` argument. It uses ``start``, ``stop``,
  ``relative_samples``, and ``label_fields`` while returning the same mutable
  ``Annotation`` as ``rdann``. The legacy ``rdann`` API remains unchanged.

**Add a readable record reader**
  ``read_record`` returns the same mutable ``Record`` or ``MultiRecord`` as
  ``rdrecord``, with explicit ``path``, ``start``, ``stop``, ``kind``,
  ``layout``, ``combine_segments``, and ``resolution`` arguments. The legacy
  ``rdrecord`` API remains unchanged. Invalid ranges reported by the new
  readers now use ``start`` and ``stop`` in their error messages.

**Clarify source location arguments**
  Document how record and annotation readers use local paths, cloud and
  PhysioNet URIs, and local archives. ``pn_dir`` remains supported for
  custom index servers while new PhysioNet calls can use an explicit URI.
  Combining a URI with ``pn_dir`` now raises a clear ``ValueError``.

**Add a readable annotation writer**
  ``write_annotations(path, annotation)`` writes a mutable ``Annotation`` to
  an explicit local or cloud filename without changing the source object.
  Annotation writing now accepts digit-prefixed annotators such as ``16a``.
  Reads retain raw label codes when a symbol or description is unknown, so
  annotations with those codes can be written without losing them. Edits to
  known symbols and descriptions are still written when other labels have no
  known name.
  The legacy ``wrann`` interfaces remain available.

**Add a readable record writer**
  ``write_record(path, record)`` writes the current values and metadata of a
  single-segment ``Record`` to a local record stem, supported cloud URI, or
  local ``.wfdb`` archive. It leaves the input object unchanged and requires
  an explicit ``kind`` or ``layout`` when several signal forms are loaded.
  The legacy ``wrsamp`` interfaces remain available.

Version 5.9.0 (Nov 2026)
------------------------

This release adds an opt-in way to read, convert, and write selected signal
values while leaving the legacy record API available. It also clarifies
legacy signal array precedence and improves write-time validation.

**Add an opt-in signal values reader**
  ``read_signal_values`` requires ``layout="uniform"`` or
  ``layout="expanded"`` and returns one physical or digital signal
  representation with a snapshot of the returned record view. Expanded layout
  preserves every sample of multi-frequency signals; uniform layout averages
  them to one value per frame. Conversions return a new view. The result can
  write a selected view to a new record path, and an adapter provides access
  to the existing WFDB writer.

**Preserve digital values when writing flattened records**
  Writing a flattened multi-segment record that holds both physical and
  digital arrays now keeps the digital values and their calibration together
  when incompatible signal formats are changed to format 32.

**Document signal array precedence in legacy records**
  Clarify which loaded array ``Record.to_dataframe`` displays and which
  ``Record.wrsamp`` writes when physical and digital values coexist. Add
  write/readback regression tests for uniform and expanded records.

**Report unsupported signal formats before writing**
  ``Record.wrsamp`` now raises a clear error for unsupported formats before
  converting physical values or creating output files. The error lists all
  writable formats, including 212.

**Validate full record and signal file names when writing**
  ``Record.wrsamp`` now rejects names with invalid characters anywhere in
  the name, preventing headers that cannot be read back.

Version 5.8.0 (Nov 2026)
------------------------

This release adds immutable logical metadata snapshots for ``Record`` and a
metadata-only way to inspect multi-segment channel layouts. Existing read and
write behavior is unchanged.

**Read multi-segment channel metadata without samples**
  ``read_multi_segment_headers`` returns the main header and the layout or
  first data segment header without loading samples or every segment header.

**Add a logical metadata snapshot for Record**
  ``Record.metadata`` returns an immutable view of the current frames,
  channels, calibration, and loaded signal forms. It reflects edits to legacy
  attributes without creating a second mutable copy of their values.

Version 5.7.0 (Nov 2026)
------------------------

This release adds a metadata-only header reader and fixes peak correction for
unsigned and narrow integer indices. Existing ``rdheader`` calls continue to
work as before.

**Add an immutable, structured header reader**
  ``read_header`` returns an immutable single- or multi-segment header with
  per-signal fields or segment references. It reads one physical header per
  call, including a named segment inside a local ``.wfdb`` archive.
  ``rdheader`` retains its existing return types and recursive option.

**Handle unsigned and narrow integer guesses in peak correction**
  ``processing.correct_peaks`` widens integer peak indices before window
  arithmetic, avoiding wraparound near signal boundaries and keeping corrected
  ``uint64`` indices usable for NumPy indexing.

Version 5.6.0 (Nov 2026)
------------------------

This release prepares the record reader for a clearer API while preserving
existing public calls. It also includes two fixes and a calibration note.

**Clarify baseline and ADC zero in record headers**
  Document how physical samples are calibrated when ``baseline`` and
  ``adc_zero`` differ, using the MIT-BIH Noise Stress Test Database as an
  example.

**Return false for records with different signal values**
  Comparing ``Record`` objects with unequal uniform or expanded signal arrays
  now returns ``False`` instead of raising an exception.

**Prepare record I/O for a clearer API**
  Record reads now keep source headers, selected ranges, and loaded signal
  modes in separate internal structures. The existing public readers and
  mutable record attributes retain their behavior.

**Round csv2ann time onsets to the nearest sample**
  ``csv2ann`` with ``time_onset=True`` now rounds onset times to the nearest
  sample instead of truncating them, so 0.29 seconds at 100 Hz gives sample 29
  instead of 28.

Version 5.5.1 (Nov 2026)
------------------------

**Explain malformed header references in wfdb check**
  When a header still contains directory prefixes after a dataset is
  reorganized, ``wfdb check`` now identifies the affected lines and shows the
  record and signal filenames expected beside the header.

Version 5.5.0 (Nov 2026)
------------------------

This release adds a way to omit excluded folders and records from the local
WFDB checker, useful when validating a mixed dataset before publication.

**Filter records when checking a dataset**
  ``check_dataset`` has an ``ignore`` argument, a function that returns True
  for paths to skip. It chooses which headers and archives to check, and the
  contents of skipped folders are not read. Signal files and segments that a
  checked record refers to are still checked.

Version 5.4.0 (Nov 2026)
------------------------

This release adds a command and Python API for checking local WFDB records
before sharing them. It also fixes precision errors in annotation comparisons
and peak detection, and corrects signal averaging at record boundaries. The
documentation now explains format 212's usable range and missing-sample value.

**Check local WFDB records before sharing**
  Use ``wfdb check PATH`` or the ``check_record`` and ``check_dataset`` Python
  functions to find malformed headers, mismatched record names, missing signal
  or segment files, inconsistent segments, truncated uncompressed signal files,
  and signal data that cannot be read. The same checks apply to ``.wfdb``
  archives.

**Avoid integer overflow when comparing annotation samples**
  ``processing.compare_annotations`` and ``Comparitor`` widen NumPy integer
  sample positions before subtracting them, so unsigned positions can match
  nearby later detections and large signed differences do not wrap.

**Preserve small differences in large integer local-peak inputs**
  ``processing.find_local_peaks`` uses its exact scanning path for integer
  values outside the range represented exactly by a double, avoiding false
  or missing peaks caused by rounding in the fast maximum filter.

**Pad waveform averages with zero in physical units**
  ``processing.sigavg`` no longer includes unrelated end-of-record samples
  through negative NumPy indices. Out-of-range positions at either end use
  the channel's digital baseline so padding is zero after calibration,
  including records with a nonzero baseline.

Version 5.3.0 (Nov 2026)
------------------------

This release adds cloud writing for records and annotations, chunked DataFrame
reads, and support for writing flattened multi-segment records. It also
corrects EDF calibration, mixed-rate reads, and EDF+ annotation timing and
decoding. EDF+ annotation channels are no longer treated as physiologic
signals; writing annotations from an annotation-only EDF file now requires an
explicit sampling frequency. See the entries below for details.

**Write WFDB records and annotations to cloud storage**
  ``wrsamp`` and ``wrann`` now accept cloud URIs in ``write_dir``, including
  S3, Google Cloud Storage, Azure Blob Storage, and in-memory filesystems.

**Iterate over long records as DataFrame chunks**
  ``wfdb.iter_dataframes`` reads one sample window at a time and yields
  pandas DataFrames with continuous time indexes, avoiding a full-record
  signal allocation. Ranged reads also work when the header omits the signal
  length.

**Reuse headers while iterating over DataFrame chunks**
  ``wfdb.iter_dataframes`` now reads each record and segment header only once
  per iterator, reducing requests for remote records.

**Correct EDF ADC resolution metadata**
  ``read_edf`` now reports the bit width of the inclusive digital range, so
  full 12-bit and 16-bit EDF channels report ``adc_res`` 12 and 16.

**Preserve EDF+ annotation timing with mixed signal rates**
  ``rdedfann`` now uses the fastest physiologic signal rate for annotation
  sample numbers by default. The selected rate is returned as ``fs`` in the
  info dictionary and stored in written WFDB annotation files.

**Correct EDF+ annotation sample numbers**
  ``rdedfann`` now converts onset times to sample numbers using the record's
  sampling frequency and rounds to the nearest sample in both return modes.

**Exclude EDF+ annotation channels from signal rates**
  ``read_edf`` now calculates sampling frequency and signal frames from
  physiologic channels only, and no longer includes ``EDF Annotations`` in
  ``sig_name`` or ``p_signal``. Annotation-only files have no signal rate:
  ``rdedfann`` returns ``None`` sample numbers unless ``fs`` is supplied, and
  writing a WFDB annotation from one now requires ``fs``.

**Decode EDF+ annotations from their original bytes**
  ``rdedfann`` now reads annotation text from the EDF digital samples, so
  physical calibration and other channels' sample rates do not alter it.
  EDF+ annotation text is decoded as UTF-8 by default.

**Make records read from EDF writable**
  ``read_edf`` now stores the computed baseline as a list, so its returned
  record can be written with ``Record.wrsamp``.

**Speed up EDF conversion and correct mixed-rate scaling**
  EDF writing now assembles data by block without per-sample Python lists.
  EDF reading averages higher-rate channels with NumPy and applies their ADC
  gain correctly when sample rates differ.

**Correct checksums in records read from EDF files**
  ``read_edf`` now computes channel checksums from the converted digital
  samples, including channels with inverted scales or averaged samples.

**Avoid an extra EDF data record at exact block boundaries**
  ``wfdb_to_edf`` no longer appends a full block of padding when the input
  signal length is an exact multiple of the EDF data record length.

**Write EDF records with inverted physical ranges**
  ``read_edf`` now reflects the digital scale of inverted channels so the
  returned record has a positive WFDB gain and can be written with ``wrsamp``.
  The shared signal file uses format 32 only when a converted sample cannot
  be stored as valid format 16 data.

**Parse EDF+ annotation delimiters correctly**
  ``rdedfann`` now preserves plus signs in annotation text, handles negative
  onsets, optional durations, and multiple annotations in a TAL.

**Evaluate filter gain at the requested frequency**
  ``processing.get_filter_gain`` no longer rounds up to a fixed frequency grid.
  This also fixes an ``IndexError`` at the Nyquist frequency and frequencies
  just below it.

**Preserve source segment ranges on flattened records**
  ``rdrecord`` now retains source segment names and frame ranges, including
  empty segments, in the ``source_segments`` attribute when flattening a
  multi-segment record. Each range is a ``wfdb.io.SourceSegment`` named tuple
  of ``(name, start, stop)``.

**Display annotation notes on plots**
  ``plot_wfdb`` can now display annotation auxiliary notes beside their markers
  when called with ``plot_aux=True``. Annotations on channels beyond the
  record's signals are now drawn on the correct axes, even when some channels
  have no annotations.

**Correct EDF calibration and mixed-rate reads**
  ``read_edf`` no longer shifts physical values by one digital unit, and it
  reads files with differing per-signal sample counts consistently. EDF+
  annotation decoding uses the corrected values. Physical samples can differ
  from the WFDB C ``edf2mit`` output by up to one digital unit when the EDF
  offset is fractional, because its baseline is rounded to an integer.

**Improve the README and PyPI project page**
  Add a task-focused quick start, clearer feature and documentation links, and
  more useful PyPI project metadata, including a link to the WFDB project site.

**Validate multi-segment header fields as lists**
  ``seg_name`` and ``seg_len`` must be lists with correctly typed elements.
  Invalid values now raise a clear ``TypeError`` before writing a header.

**Avoid FLAC seek failures in older SoundFile builds**
  Require SoundFile 0.13.1 or newer so supported wheels use updated bundled
  FLAC libraries. Document the separate system-library requirement.

**Read digital variable-layout records with absent channels**
  ``rdrecord`` and ``iter_dataframes`` now handle windows where a requested
  channel has no samples in any selected segment. Those channels are filled
  with a missing-value marker instead of raising ``KeyError``.

**Write flattened multi-segment records**
  Records returned by ``rdrecord`` with ``m2s=True`` can now be written after
  assigning a new record name and signal file names. Missing write metadata is
  filled in, and incompatible or unknown formats are converted to format 32.
  The caller's record is not changed. Records with conflicting source units
  require an explicit ``units`` value.

Version 5.2.0 (Nov 2026)
------------------------

This release changes ``rdann`` and ``Annotation.apply_range`` to stop before
``sampto``, as ``rdrecord`` and ``rdsamp`` do, so an annotation exactly at
``sampto`` is no longer included (pass ``sampto + 1`` for the old result).
``get_dbs`` works again after a change on PhysioNet, ``pn_dir`` reads record
names that include folders, and ``read_edf``, ``rdedfann`` and ``read_wav``
read ``physionet://`` and other URIs. Headers with a base time or date in
another form can now be read, multi-segment records are no longer left partly
written after an error, and ``wrsamp`` warns before replacing another record's
signal files. ``processing.bxb`` is a new development feature that compares
annotation files as the WFDB ``bxb`` program does. See the entries below for
details.

**Beat-by-beat comparison of annotations, as WFDB bxb does (development feature)**
  ``processing.bxb`` and ``processing.bxb_record`` compare a test annotation
  file with a reference annotation file beat by beat, as the ``bxb`` program
  of the WFDB Software Package does for the ANSI/AAMI EC57 and EC38
  standards. The result holds the comparison matrix and the QRS, VEB and SVEB
  sensitivity and positive predictivity, RMS RR interval error and shutdown
  statistics, and gives the standard and line-format reports of ``bxb``.
  ``processing.sumstats`` combines the results of several records, as WFDB
  ``sumstats`` does. These functions were written from the standards and the
  documentation of ``bxb``, and by comparing results with it, without
  reference to its source code. They are a development feature: their
  interface may change, and their results should be checked against ``bxb``
  before they are used for reporting.

**Read EDF and WAV files from physionet:// and other URIs**
  ``read_edf``, ``rdedfann`` and ``read_wav`` now take a cloud URI as
  ``record_name``, such as ``physionet://chbmit/1.0.0/chb01/chb01_01.edf``,
  ``s3://`` or ``memory://``, as ``rdrecord`` and ``rdann`` do, and read the
  file without saving a copy. All of the functions that take ``pn_dir`` now
  also take a ``physionet://`` URI. Output files written by ``wfdb_to_edf``
  and ``wfdb_to_wav`` for a URI are named after the record, on every platform.

**Correct unsorted peak guesses near the signal start**
  ``correct_peaks`` now applies its boundary adjustment to every near-start
  guess, including those listed after a later guess, while preserving input
  order.

**Make docstring examples runnable outside the source tree**
  Replace repository-only sample paths with published PhysioNet records or
  self-contained data, correct API calls and doctest prompts, and show printed
  output accurately.

**Read format 61 signals with smooth_frames=False**
  ``rdrecord`` with ``physical=False`` and ``smooth_frames=False`` failed with ``ValueError: invalid literal for int()`` for records with format 61 signals, which are stored in big-endian byte order. These signals are now returned with the requested native dtype.

**Fix peak detection for integer signals**
  ``processing.find_peaks`` now compares integer samples without subtracting
  them first, avoiding overflow for signed samples and errors for unsigned
  samples. This also preserves differences between large 64-bit integers.

**Fix get_dbs, which PhysioNet no longer supported**
  ``get_dbs`` failed with a 404 error, because PhysioNet has removed the
  ``/rest/database-list/`` page that it read. It now lists databases through
  PhysioNet's API, using the ``physionet`` package, and returns the slug and
  title of the latest version of each database, as before.

**Read headers whose base time or date is in another form**
  ``rdheader``, ``rdrecord`` and ``rdsamp`` raised a ``ValueError`` for a
  header whose base date is not a DD/MM/YYYY date (such as ``25.12.2020``)
  or whose base time is a year, so the record could not be read at all, and
  read a time and date in another order (such as ``05-Feb-2020 11:39:16``,
  in the 2020 and 2021 Challenges) as a wrong time. As in the WFDB library, a
  base time or date that is not valid is now ignored with a warning, and the
  rest of the record is read as usual.

**Leave no partly written multi-segment record after an error**
  ``MultiRecord.wrsamp`` wrote the main header and the earlier segments
  before finding that a later segment could not be written, which left a
  partly written record. It now writes the files into a temporary folder in
  ``write_dir``, and moves them into place only once every segment has been
  written. Files that are replaced keep their permissions, and if a move
  fails, the files already moved are removed and the replaced files are
  restored. The files are moved one at a time, so a program reading them
  meanwhile, or a crash while they are moved, can still see a mix of files.
  A segment without the signal to write, or without
  ``samps_per_frame`` when writing expanded signals, now raises a
  ``ValueError`` that names the segment, instead of a ``TypeError``. A
  relative ``wfdb_archive`` path is now relative to ``write_dir``, as it is
  for ``Record.wrsamp``.

**Normalize constant signals to the middle of the bounds**
  ``normalize_bound`` raised a ``ZeroDivisionError`` for a constant integer
  signal, and returned NaN (with warnings) for a constant float signal. Both
  are now normalized to the middle of the bounds.

**Avoid integer overflow when normalizing signal bounds**
  ``normalize_bound`` now computes the range of integer signals without
  wrapping, so large signed ranges map to the requested bounds.

**Avoid overflow with NumPy integer normalization bounds**
  ``normalize_bound`` now widens NumPy integer bounds before subtracting them,
  preventing overflow when their difference exceeds the bounds' dtype.

**Preserve small differences in large integer signals when normalizing**
  ``normalize_bound`` now subtracts an integer signal's minimum exactly before
  scaling, so large offsets do not lose small differences, and the results are
  always within the requested bounds.

**Set axis labels in plot_wfdb, and fix xlabel in plot_items**
  ``plot_wfdb`` takes ``xlabel`` and ``ylabel`` arguments, lists with a label
  for each channel, to replace the default labels (the time unit, and the
  signal names and units). ``plot_items`` failed with an ``AttributeError``
  whenever ``xlabel`` was given, and now sets the labels.

**Read PhysioNet records whose names include folders**
  ``rdrecord``, ``rdsamp``, ``rdheader`` and ``rdann`` with ``pn_dir`` now
  read a record name that starts with folders, such as
  ``rdrecord("files/p1000/p10000032/s40689238/40689238",
  pn_dir="mimic-iv-ecg/1.0")``, from those folders of the database. They used
  to drop the folders and look for the record at the top of the database,
  which failed with a "file not found" error.

**rdann and Annotation.apply_range stop before sampto, as rdrecord does**
  ``rdann`` and ``Annotation.apply_range`` used to include an annotation at
  sample ``sampto``, while ``rdrecord`` and ``rdsamp`` return the samples
  before it. They now return the annotations before ``sampto``, so that the
  annotations read with a signal's range are within that signal, and can index
  it when read with ``shift_samps=True``. To include an annotation at a given
  sample, pass one more than that sample as ``sampto``.

**Warn when a renamed record would replace another record's signal files**
  ``Record.wrsamp`` names the header after ``record_name`` and the signal
  files by ``file_name``, so writing a record that was read under a new
  ``record_name``, next to the original, replaced the original's signal
  files without any sign. It now warns when writing would replace an existing
  signal file that the record's own header in ``write_dir`` does not list. The
  documentation of ``wrsamp`` and ``file_name`` now explains this, with an
  example of saving a copy under a new name.

**Write custom annotation symbols of more than one character**
  ``wrann`` and ``Annotation.wrann`` failed with a ``TypeError`` when a custom
  label's symbol had more than one character, and symbols were limited to 3
  characters. Symbols may now have any length (and still no whitespace), as
  in the WFDB library, and ``rdann`` reads them. A custom label is stored as
  a note of at most 255 Latin-1 characters ("<number> <symbol>
  <description>"), and ``wrann`` now raises a ``ValueError`` for a longer one,
  which it used to write as a file that could not be read.

**Do not apply skew twice to rewritten records**
  ``Record.wrsamp`` no longer writes the skew of a record whose signals were read with the skew applied. The samples were written already aligned but the header kept the skew, so reading the new record shifted those signals a second time. ``wfdb_to_wav`` with ``write_header=True`` had the same problem. The ``skew`` attribute is unchanged, and records read with ``ignore_skew=True`` are still written with their skew.

Version 5.1.0 (Nov 2026)
------------------------

This release reads records and annotations from PhysioNet through the
``physionet`` package, which is now a dependency: ``physionet://`` URIs, such
as ``physionet://mitdb/1.0.0/100``, and ``pn_dir`` read only the parts of signal
files that are needed, ``dl_database`` and ``dl_files`` check each file against
the database's checksums, and restricted databases can be read and downloaded
after ``physionet login``. ``xqrs_detect`` and ``gqrs_detect`` are faster.
``rdann`` now raises a ``ValueError`` when ``sampto`` is not greater than
``sampfrom``, including ``sampto=0``, which used to return every annotation.
See the entries below for details.

**Keep every annotation field in Annotation.apply_range**
  ``Annotation.apply_range`` now keeps the same annotations in every field that is set, including ``symbol`` and ``description``, which it used to leave unchanged, so that they no longer matched ``sample``. It also works on an annotation read by ``rdann`` with the default ``return_label_elements``, where ``label_store`` is ``None``, instead of failing with a ``TypeError``.

**Download databases with the physionet package**
  ``dl_database`` and ``dl_files`` now download files with the ``physionet`` package (0.7.2 or later). Each file is checked against the database's checksum list, a file that is already saved with the right content is skipped, a partly downloaded one is completed, ``overwrite=True`` replaces each saved file only once its new copy is complete and checked, and restricted databases can be downloaded after ``physionet login``. ``dl_database`` finds which annotation files there are from the checksum list instead of requesting each one, which makes downloading three MIT-BIH records with their annotations take 20 requests instead of 38. ``dl_files`` reports a file that the database does not have before downloading anything. With a database index URL set by ``set_db_index_url``, files are downloaded from that server as before.

**Speed up find_local_peaks and XQRS**
  ``find_local_peaks`` now finds the largest value around each sample with ``scipy.ndimage.maximum_filter1d`` instead of checking each sample in a Python loop, and is about 20 times faster. ``XQRS`` uses it to find candidate peaks, so QRS detection with ``xqrs_detect`` is about 10 times faster (35 ms instead of 380 ms for the 30-minute MIT-BIH record 100). The peaks found are unchanged.

**Speed up gqrs_detect**
  ``gqrs_detect`` now computes its smoothing and QRS matched filters for the whole signal with NumPy, instead of one sample at a time in Python, and is about 4 times faster (0.36 seconds instead of 1.4 for the 30-minute MIT-BIH record 100). The detected QRS locations are unchanged.

**Read records from PhysioNet with physionet:// URIs**
  ``rdrecord``, ``rdsamp``, ``rdheader`` and ``rdann`` now accept ``physionet://`` URIs such as ``physionet://mitdb/1.0.0/100``, which read from PhysioNet through the ``physionet`` package, now a dependency. Only the parts of signal files that are needed are read (header and annotation files are read in full), and restricted databases can be read after ``physionet login``. ``fsspec`` 2025.7.0 or later is now required, as for the ``physionet`` package.

**Read pn_dir records through the physionet package**
  Records, headers and annotations read with ``pn_dir`` (and EDF and WAV files read with ``pn_dir`` by ``read_edf`` and ``read_wav``) are now read through the ``physionet`` package, as ``physionet://`` URIs are. Open databases are read directly from the AWS open data mirror, which makes reading part of a record from MIT-BIH about twice as fast, and restricted databases can be read after ``physionet login``. The latest version of a database, used when ``pn_dir`` has no version, is now looked up with the PhysioNet API once per database, and retried if PhysioNet is unavailable, instead of reading the database's web page on every call. With a database index URL set by ``set_db_index_url``, files are read from that server as before.

**Apply sampfrom in rdann without sampto**
  ``rdann`` now returns only the annotations at or after ``sampfrom`` when ``sampto`` is not given. It used to ignore ``sampfrom`` and return every annotation in the file, which gave negative sample numbers with ``shift_samps=True``. ``Annotation.apply_range`` with ``sampto=None`` now keeps annotations up to the end without assuming they are sorted, and no longer fails when there are no annotations.

**Reject sampto=0 in rdann, and summarize no annotations**
  ``rdann`` now raises a ``ValueError`` when ``sampto`` is not greater than ``sampfrom``, as ``rdrecord`` does. ``sampto=0`` used to return every annotation, but with ``sampfrom`` it returned none. With ``summarize_labels=True``, ``rdann`` and ``Annotation.get_contained_labels`` no longer fail with ``KeyError: 'n_occurrences'`` when there are no annotations, for example when ``sampfrom`` is after the last one.

Version 5.0.0 (Nov 2026)
------------------------

This release adds ``.wfdb`` archive support and requires Python 3.11 or newer.
``ann2rr`` now uses only beat annotations by default and selects intervals by
their ending times in the record. Pass ``all_annotations=True`` to include
non-beat annotations. See the entries below for details.

**Fix writing channels that are entirely NaN**
  ``wrsamp`` and ``calc_adc_params`` no longer fail with ``cannot convert float NaN to integer`` when a channel contains only NaN values, and no longer emit an "All-NaN slice encountered" warning for such channels.

**Reject negative infinity in expanded signals**
  ``calc_adc_params`` now raises "Signal contains inf" when ``e_p_signal`` contains ``-inf``, as it already did for ``p_signal``, instead of failing with ``cannot convert float NaN to integer``.

**Return 0 from calc_mean_hr when all intervals are filtered out**
  ``calc_mean_hr`` now returns 0 when ``min_rr`` or ``max_rr`` removes every R-R interval, as it does for empty input. It used to return ``nan`` with a "Mean of empty slice" warning.

**Accept lists in calc_mean_hr with min_rr or max_rr**
  ``calc_mean_hr`` now accepts R-R intervals as a list when ``min_rr`` or ``max_rr`` is given. It used to raise a ``TypeError``.

**Allow empty annotations in compare_annotations**
  ``compare_annotations`` (``Comparitor.compare``) no longer fails when the reference or test annotations are empty, for example when a detector finds no beats. The sensitivity or positive predictivity that cannot be computed is NaN.

**Fix test annotations matched twice in compare_annotations**
  ``compare_annotations`` (``Comparitor.compare``) could match one test annotation to two reference annotations, which gave a negative number of false positives and a positive predictivity above 1. Each test annotation is now matched at most once. Results are unchanged when no annotation was matched twice.

**Check that QRS indices are increasing in compute_hr**
  ``compute_hr`` now raises a ``ValueError`` if ``qrs_inds`` is not strictly increasing. Repeated beats used to give a ``ZeroDivisionError`` (or ``inf`` for NumPy arrays), and beats out of order gave a negative heart rate.

**Use the last RR interval in compute_hr**
  ``compute_hr`` now uses the interval between the last two beats for the heart rate after the last beat, instead of repeating the previous rate. With exactly two beats it now returns their rate after the second beat instead of only NaN.

**Fix correct_peaks for peaks near the start of the signal**
  ``correct_peaks`` no longer moves peaks within ``search_radius`` samples of the start of the signal to the wrong place, often before the start (for example ``-6`` instead of ``0``). The offset for these peaks was subtracted instead of added.

**Fix search window in correct_peaks**
  ``correct_peaks`` now searches ``search_radius`` samples on both sides of each peak, including the last sample of the signal. It used to stop one sample short on the right, so a peak exactly ``search_radius`` samples after the original index, or on the last sample, could not be found.

**Fix parameter handling in csv_to_wfdb**
  ``csv_to_wfdb`` now builds the same ``Record`` whether it writes files or returns the record (``record_only=True``), so all header parameters (such as ``dat_file_name``, ``counter_freq``, ``base_counter``, ``skew``, ``byte_offset``, ``adc_res`` and ``adc_zero``) are written instead of being ignored. Single values of any numeric type (including NumPy scalars and floats) are used for all channels, and an explicit ``0`` is no longer replaced by the default. The initial value and checksum are computed from the digital samples, and the default ADC resolution now follows ``fmt`` in both modes. The ``samps_per_frame``, ``init_value`` and ``checksum`` arguments are deprecated and ignored. The parameter descriptions in the docstring have been corrected.

**Reduce memory use when writing format 16, 24 and 32 signals**
  ``wrsamp`` and ``wr_dat_file`` now convert signals in formats 16, 24 and 32 to bytes directly, instead of splitting every sample into separate byte arrays. For a 4-hour, 8-channel record at 500 Hz, the peak memory used to pack a format 16 signal drops from about 2 GB to 110 MB, and packing is about 13 times faster. The written files are unchanged.

**Drop support for Python 3.9 and 3.10**
  The minimum supported Python version is now 3.11. The package is now also tested with Python 3.14 and 3.15.

**Include the right edge of the window in find_local_peaks**
  ``find_local_peaks`` now compares each sample with ``radius`` samples on both sides, as documented, and is about 3 times faster. The sample ``radius`` positions to the right, and the last sample of the signal, used to be left out. ``XQRS`` uses ``find_local_peaks`` to find candidate peaks, so its detections may change slightly.

**Read units containing any non-whitespace characters**
  Header files with units containing characters such as ``.`` or ``*`` (for example ``a.u.`` or ``uV*s``) are now read correctly. The units used to be cut off at the first such character, and the rest of the signal line (ADC resolution, ADC zero and so on) ended up in the signal name.

**Read records from memory**
  ``rdrecord``, ``rdsamp`` and ``rdheader`` now accept ``memory://`` URIs, which read from the in-memory filesystem of ``fsspec``, as ``rdann`` already did. This also makes cloud URIs work for signal files and multi-segment records on Windows, where the file paths used to be built with backslashes.

**Raise minimum versions of dependencies**
  The minimum versions of ``soundfile`` (0.12.1), ``matplotlib`` (3.8.0) and ``requests`` (2.31.0) have been raised. The minimum versions of the other dependencies are unchanged.

**Write variable layout multi-segment records**
  ``MultiRecord.wrsamp`` can now write variable layout multi-segment records, such as those read with ``rdrecord(..., m2s=False)``. Previously, writing the layout header failed because its signals have no samples (format ``0``, file name ``~``).

**Validate multi-segment record writes**
  ``MultiRecord.wrsamp`` now checks the segment lengths and sampling frequencies of all segments before writing any files, instead of writing a segment whose length does not match ``seg_len``.

**Plot annotations outside the signal**
  ``plot_items`` and ``plot_wfdb`` no longer fail with an ``IndexError`` when an annotation is after the end of the signal, and no longer draw annotations before the start of the signal at values from its end. These annotations are now drawn at zero, as for channels without a signal, with a warning suggesting ``shift_samps=True`` in ``rdann``.

**Raise errors when rdann reads fs from the header**
  When an annotation file doesn't store the sampling frequency, ``rdann`` reads it from the record's header. It used to ignore any error from that, for example when the header couldn't be downloaded from PhysioNet, and return the annotation with ``fs`` set to ``None``. Now only a missing header is ignored, and other errors are raised.

**Accept pathlib.Path record names in rdann**
  ``rdann`` now accepts a ``pathlib.Path`` (or other path-like object) as ``record_name``, as ``rdrecord``, ``rdsamp`` and ``rdheader`` already do. It used to fail with ``TypeError: unsupported operand type(s) for +``.

**Speed up reading annotation files**
  ``rdann`` now decodes annotation files using plain Python integers instead of indexing a NumPy array one byte at a time. Reading annotations is about 2 to 3 times faster (a 100,000-beat file now takes about 75 ms instead of 175). The annotations read are unchanged.

**Fix rdedfann for EDF+ annotations**
  ``rdedfann`` no longer passes obsolete options to ``read_edf`` and can read
  EDF+ annotations again.

**Read remote FLAC files with fewer requests**
  Remote files read in small pieces, such as FLAC signal files on PhysioNet, now use larger requests as reading goes on (up to 8 MB) instead of one request for every 32 kB. Reading a 7.4 MB MIMIC-IV signal file now takes 8 requests instead of 229, which saves several minutes per file.

**Add timeouts to requests for remote files**
  Requests for files on PhysioNet (and other web servers) now time out if the server does not respond (10 seconds to connect, and 60 seconds to wait for data), instead of waiting indefinitely. A ``requests.exceptions.Timeout`` (``ConnectTimeout`` or ``ReadTimeout``) is raised in this case.

**Fix resample_sig for signals starting with NaN**
  ``resample_sig`` (and the functions that use it, such as ``resample_singlechan`` and ``resample_multichan``) returned only NaN values if the signal started with NaN. Leading NaN values now take the first valid value before resampling, as trailing ones already took the last.

**Keep missing values missing in resample_sig**
  ``resample_sig`` (and ``resample_singlechan`` and ``resample_multichan``) now return NaN for output samples with a NaN input value within half an output sample spacing (or within one input sample, when upsampling). NaN values are still filled before resampling, so the rest of the signal is unaffected, but the filled values are no longer returned as if they were real data.

**Use Ruff for formatting and linting**
  The ``dev`` extra now includes ``ruff`` instead of ``black`` and ``pylint``, and the code is formatted with a line length of 88 (the default).

**Speed up the digital range check when writing records**
  ``wrsamp`` now uses NumPy to check that digital samples are within the range of each format, instead of Python's built-in ``min`` and ``max``. Writing a 4-hour, 8-channel record at 500 Hz in format 16 now takes about 0.5 seconds instead of 3. The written files are unchanged.

**Clarify smooth_frames behavior**
  The ``rdrecord`` documentation now explains that ``smooth_frames`` controls
  the output structure even when every channel has one sample per frame.

**Fix smoothing of frames with invalid samples**
  When a signal with more than one sample per frame is read with ``smooth_frames=True`` (the default), a frame that contains an invalid sample now gives an invalid value (NaN in physical units), as in the WFDB library. The invalid sample value used to be averaged with the other samples, which gave a large but valid-looking value.

**Fix drifting timestamps in to_dataframe**
  ``Record.to_dataframe`` now computes the timestamp of each sample directly. Previously the sample interval was truncated to whole nanoseconds and added up, so for sampling frequencies such as 360 Hz or 62.4725 Hz the timestamps drifted by up to about a millisecond over a long record. The index no longer has a ``freq`` attribute.

**Build with uv_build**
  The package is now built with ``uv_build`` instead of ``hatchling``. The version number is specified in ``pyproject.toml`` only, and ``wfdb.__version__`` is read from the installed package metadata (it is ``"unknown"`` if the package is run from a source tree without being installed).

**Read and write .wfdb archive files**
  A record can be stored in a single ``.wfdb`` archive file (a ZIP file containing the header and signal files). ``rdrecord``, ``rdsamp``, ``rdheader`` and ``rdann`` read a record or its annotations from an archive when given the path of the archive, and ``wrsamp`` writes a record into an archive with the new ``wfdb_archive`` argument. Multi-segment records are supported, with all their segments stored in the same archive.

**Fix wfdb_to_mat encoding, slicing, and header metadata**
  ``wfdb_to_mat`` now passes ``channels`` to ``rdrecord`` and computes output
  length from the sliced record. It writes 8-bit (offset binary) and 32-bit
  MAT files with proper data types and 8-byte MAT v5 padding, preserves missing
  samples, clears already-applied channel skew, handles unset ``adc_res`` and
  ``adc_zero`` fields, updates header checksums, and handles forward-slash
  record paths across platforms.

**Preserve shifted samples in wfdb_to_mat**
  ``wfdb_to_mat`` now chooses a wider output type when samples shifted by
  ``adc_zero`` do not fit the type suggested by the header. It raises an error
  instead of silently wrapping samples that cannot fit in a 32-bit MAT file.

**Fix channels and invalid samples in wfdb_to_wav**
  ``wfdb_to_wav`` now writes only the signals selected with ``channels``, which it used to ignore. Invalid samples are written as -32768, the format 16 invalid value, so they are read back as missing. For a resolution below 12 bits, they used to overflow and become 0. The samples are now read as digital values, instead of being read as physical values and converted back.

**Fix wfdb_to_wav failing for every record**
  ``wfdb_to_wav`` now reads the record with ``smooth_frames=True``, since a .wav file holds one sample per frame for each signal. It used to read the expanded samples, and then failed with an ``AttributeError`` (a ``TypeError`` in older versions) because ``p_signal`` was not set. With ``write_header=True``, the header now gives one sample per frame for each signal, as in the .wav file, so a converted record with more than one sample per frame can be read back.

**Reject aux notes that can't be written in wrann**
  ``wrann`` now raises a ``ValueError`` if an ``aux_note`` is longer than 255 characters or contains characters outside Latin-1, instead of writing a corrupt annotation file. A longer note used to be read back as many extra annotations, and other characters were silently replaced.

**Allow None for annotations without notes in wrann**
  ``wrann`` now accepts ``None`` in ``aux_note`` for annotations without a note, as the docstring says, and writes it the same way as an empty string. It used to raise a ``TypeError``.

**Accept sample numbers stored as floats in wrann**
  ``wrann`` now accepts a ``sample`` array of floats if all the values are whole numbers (as from a detector that returns floats), and writes them as integers. Other floats, such as ``20.5`` or NaN, raise a ``ValueError``. Float arrays used to fail with ``TypeError: ufunc 'bitwise_and' not supported for the input types``.

**Fix writing physical-only records**
  ``Record.wrsamp`` now temporarily converts physical signals to digital samples
  when the corresponding digital signals are missing, then restores the record.

**Speed up XQRS backsearch**
  ``XQRS`` no longer rechecks peaks that an earlier backsearch already rejected. Long stretches without QRS complexes (for example a disconnected lead) made detection take quadratic time, up to hours on long records. The detected QRS locations are unchanged.

**Prevent ADC overflow with float32 signals**
  ADC parameter calculation and conversion now use float64 arithmetic for
  float32 physical signals. Samples near digital format limits no longer fail
  validation because of a one-value rounding overflow.

**Use only beat annotations in ann2rr**
  ``ann2rr`` now computes intervals between beat (QRS) annotations only, as the WFDB ``ann2rr`` program does, so rhythm changes, comments and other non-beat annotations no longer split an RR interval in two. The first interval is still measured from the start of the record. To include all annotations as before, pass ``all_annotations=True`` (the equivalent of ``ann2rr -A``).

**Select intervals by time in the record in ann2rr**
  The ``start_time`` and ``stop_time`` arguments of ``ann2rr`` now select intervals by when they end in the record, as the WFDB ``ann2rr`` program's ``-f`` and ``-t`` options do, and the first interval is measured from ``start_time``. They used to filter intervals by their length instead. A ``start_time`` after ``stop_time`` now raises a ``ValueError``.

**Fix get_contained_labels with pandas 3**
  ``Annotation.get_contained_labels`` no longer raises a ``TypeError`` with pandas 3 for annotations without ``label_store`` values, such as those read with ``rdann`` by default.

**Fix record name and add write directory in csv2ann**
  ``csv2ann`` now takes the record name from the CSV file name without its directory and extension, as ``csv_to_wfdb`` does. Paths with a directory (such as ``data/x.csv``) used to fail when writing, and ``./x.csv`` gave an empty name. The annotation file is written to the new ``write_dir`` argument, which defaults to the current directory. ``csv2ann`` is now included in the API documentation.

**Fix rr2ann with times and with a symbol column**
  ``rr2ann`` with ``as_time=True`` now rounds times to the nearest sample instead of truncating them, so (for example) 0.29 seconds at 100 Hz gives sample 29 instead of 28. Intervals in samples with a second column of symbols no longer raise an error, and fractional intervals are summed before rounding.

Version 4.3.1 (Feb 2026)
-----------------------------

**Add fix for Pandas 3.0**
  In Pandas 3.0, DataFrame.set_index() no longer accepts a raw numpy array as the keys argument. Adds fix by wrapping the index array in pd.Index().

**Fix ADC formula**
  Fixes [formula for ADC gain](https://github.com/MIT-LCP/wfdb-python/pull/551).

**Allow multifrequency signals to be written with expanded argument**
  Allow [expanded parameter in MultiRecord.wrsamp](https://github.com/MIT-LCP/wfdb-python/pull/555).

**Date validation when saving multi-segment records**
  Adds validation check for date and time fields in headers when saving  multi-segment records.

Version 4.3.0 (Apr 2025)
-----------------------------

**Bump Sphinx to 7.0.0**
  Bump Sphinx to 7.0.0

**Integrate `fsspec` for reading WFDB files from the cloud**
  Enables reading WFDB files from cloud URLs


Version 4.2.0 (Jan 2025)
-----------------------------

**Add support for Numpy 2.0**
  Fixes were added to address [changes to type promotion](https://numpy.org/devdocs/numpy_2_0_migration_guide.html#changes-to-numpy-data-type-promotion) that led to overflow errors (e.g. https://github.com/MIT-LCP/wfdb-python/issues/493). 

**Fix UnboundLocalError in GQRS algorithm**
  Fixes the GQRS algorithm to address an `UnboundLocalError`.

**Support write directory in `csv_to_wfdb`**
  `write_dir` can now be specified when calling `csv_to_wfdb`.

**Use uv for for package management**
  Moves package management from poetry to uv.

**Fix misordered arguments in `util.lines_to_file`**
  Fixes misordered arguments in `util.lines_to_file`.

**Allow signals to be written with unique samples per frame**
  Adds capability to write signal with unique samps_per_frame to `wfdb.io.wrsamp`.

**Allow expanded physical signal in `calc_adc_params`**
  Updates `calc_adc_params` to allow an expanded physical signal to be passed. Previously only a non-expanded signal was allowed.

**Allow selection of channels when converting to EDF**
  Fixes the `wfdb-to_edf()` function to support an optional channels argument.

**Migrates Ricker wavelet from SciPy to WFDB after deprecation**
  The Ricker wavelet (`scipy.signal.ricker`) was removed in SciPy v1.15, so the original implementation was migrated to the WFDB package.

**Miscellaneous style and typing fixes**
  Various fixes were made to code style and handling of data types.


Version 4.1.2 (June 2023)
-----------------------------

**Handle more than 8 compressed signals in wrsamp**
  Previously, the package did not support writing of compressed records with more than 8 channels.

**Use int64 instead of int for ann2rr**
  Fixes 'np has no attribute np.int' error raised when running ann2rr.

Version 4.1.1 (April 2023)
-----------------------------

**Remove upper bound on dependencies**
  Previously, the package provided restrictive caps on version number of dependencies. These caps have been removed.

**Miscellaneous style and typing fixes**
  Various fixes were made to code style and handling of data types.


Version 4.1.0 (December 2022)
-----------------------------

**Converting a record into a DataFrame**
  The new method :meth:`wfdb.Record.to_dataframe` can be used to convert signal data from a Record object into a Pandas DataFrame, which can then be manipulated using Pandas methods.

**Locating signals in a multi-segment record**
  The new method :meth:`wfdb.MultiRecord.contained_ranges` can be used to search for time intervals within a record that contain a specific channel.  The method :meth:`wfdb.MultiRecord.contained_combined_ranges` searches for time intervals that contain several specific channels at once.

**Writing custom annotation symbols**
  The :func:`wfdb.wrann` function can now be used to write annotations with custom annotation types (``symbol`` strings.)  Custom annotation types must be defined using the ``custom_labels`` argument.

**Correct rounding when converting floating-point signal data**
  When calling :func:`wfdb.wrsamp` with a ``p_signal`` argument, input values will be *rounded* to the nearest sample value rather than being *truncated* towards zero.  The same applies to the :meth:`wfdb.Record.adc` method.

**Writing signals in compressed format**
  The :func:`wfdb.wrsamp` function, and the :meth:`wfdb.Record.wrsamp` method, now support writing compressed signal files.  To write a compressed file, set the ``fmt`` value to ``"508"`` (for an 8-bit channel), ``"516"`` (for a 16-bit channel), or ``"524"`` (for a 24-bit channel).

**Decoding non-ASCII text in EDF files**
  The :func:`wfdb.io.convert.edf.read_edf` and :func:`wfdb.io.convert.edf.rdedfann` functions now take an optional argument ``encoding``, which specifies the character encoding for text fields.  ISO-8859-1 encoding is used by default, in contrast to older versions of the package which used UTF-8.

**Bug fixes when writing signal metadata**
  When calling :meth:`wfdb.Record.wrsamp`, the checksum and samples-per-frame fields in the header file will correctly match the signal data, rather than relying on attributes of the Record object.
