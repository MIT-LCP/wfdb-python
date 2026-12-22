io
==

The input/output subpackage contains classes used to represent WFDB
objects, and functions to read, write, and download WFDB files. This page
describes each function and class. The :doc:`I/O guide <io-guide>` explains
how to use them, with examples.

.. py:module:: wfdb.io

.. contents:: On this page
    :local:
    :depth: 1


WFDB Records
------------

.. autosummary::

    read_record
    read_segments
    write_record
    write_signals
    write_segments
    SegmentedRecordWriter
    frame_rate
    split_segments
    TimedSegment
    iter_dataframes
    RecordData
    UniformSignals
    ExpandedSignals
    SourceSelection
    SegmentedRecordData
    SegmentedRecordMetadata
    SegmentData

.. autofunction:: read_record

.. autofunction:: read_segments

.. autofunction:: write_record

.. autofunction:: write_signals

.. autofunction:: write_segments

.. autoclass:: SegmentedRecordWriter
    :members: add, close, abort, n_frames

.. autofunction:: frame_rate

.. autofunction:: split_segments

.. autoclass:: TimedSegment
    :members: fill

.. autofunction:: iter_dataframes

.. autoclass:: RecordData
    :members: to_physical, to_digital, to_legacy_record, select,
              with_values, with_channels, with_calibration, with_comments,
              shift_time, write

.. autoclass:: UniformSignals

.. autoclass:: ExpandedSignals

.. autoclass:: SourceSelection

.. autoclass:: SegmentedRecordData

.. autoclass:: SegmentedRecordMetadata

.. autoclass:: SegmentData


Headers and Metadata
--------------------

.. autosummary::

    read_header
    read_multi_segment_headers
    read_channel_header
    SingleSegmentHeader
    MultiSegmentHeader
    MultiSegmentHeaderBundle
    SignalHeader
    SegmentReference
    RecordMetadata
    LogicalSignalMetadata
    ChannelMetadata
    SignalStorageMetadata

.. autofunction:: read_header

.. autofunction:: read_multi_segment_headers

.. autofunction:: read_channel_header

.. autoclass:: SingleSegmentHeader

.. autoclass:: MultiSegmentHeader

.. autoclass:: MultiSegmentHeaderBundle

.. autoclass:: SignalHeader

.. autoclass:: SegmentReference

.. autoclass:: RecordMetadata

.. autoclass:: LogicalSignalMetadata

.. autoclass:: ChannelMetadata

.. autoclass:: SignalStorageMetadata


Legacy Records
--------------

The mutable ``Record`` and ``MultiRecord`` classes, and the functions that
read and write them.

.. autosummary::

    rdrecord
    rdheader
    rdsamp
    wrsamp
    sampfreq
    signame
    wfdbdesc
    wfdbtime
    Record
    MultiRecord
    SourceSegment
    SegmentView

.. autofunction:: rdrecord

.. autofunction:: rdheader

.. autofunction:: rdsamp

.. autofunction:: wrsamp

.. autofunction:: sampfreq

.. autofunction:: signame

.. autofunction:: wfdbdesc

.. autofunction:: wfdbtime

.. autoclass:: Record
    :members: metadata, get_frame_number, get_elapsed_time, get_absolute_time,
              write, wrsamp, wrheader, adc, dac, to_dataframe, set_defaults,
              set_d_features, set_p_features, calc_adc_params, calc_checksum,
              smooth_frames, check_field

.. autoclass:: MultiRecord
    :members: segment_views, get_frame_number, get_elapsed_time, get_absolute_time,
              wrsamp, wrheader, set_defaults, check_field, multi_to_single,
              contained_ranges, contained_combined_ranges

.. autoclass:: SourceSegment

.. autoclass:: SegmentView


Checking WFDB Records
---------------------

.. autosummary::

    check.check_record
    check.check_dataset
    check.CheckIssue

.. automodule:: wfdb.io.check
    :members: check_record, check_dataset, CheckIssue

.. currentmodule:: wfdb.io


WFDB Annotations
----------------

.. autosummary::

    read_annotations
    write_annotations
    rdann
    wrann
    merge_annotations
    mrgann
    show_annotation_labels
    show_annotation_classes
    show_ann_labels
    show_ann_classes
    Annotation

.. autofunction:: read_annotations

.. autofunction:: write_annotations

.. autofunction:: rdann

.. autofunction:: wrann

.. autofunction:: merge_annotations

.. autofunction:: mrgann

.. autofunction:: show_annotation_labels

.. autofunction:: show_annotation_classes

.. autofunction:: show_ann_labels

.. autofunction:: show_ann_classes

.. autoclass:: Annotation
    :members: write, wrann


Source Locations
----------------

.. autosummary::

    find_record
    wfdb_search_path

.. autofunction:: find_record

.. autofunction:: wfdb_search_path


WFDB Archives
-------------

.. autosummary::

    archive.create_archive
    archive.WFDBArchive

.. autofunction:: wfdb.io.archive.create_archive

.. autoclass:: wfdb.io.archive.WFDBArchive
    :members: namelist, exists, file_size, open, header_file_name,
              read_header, write, add_file, close, abort


Downloading
-----------

.. autosummary::

    download_records
    list_records
    dl_files
    dl_database
    list_databases
    get_dbs
    get_record_list
    set_db_index_url

.. autofunction:: download_records

.. autofunction:: list_records

.. autofunction:: dl_files

.. autofunction:: dl_database

.. autofunction:: list_databases

.. autofunction:: get_dbs

.. autofunction:: get_record_list

.. autofunction:: set_db_index_url
