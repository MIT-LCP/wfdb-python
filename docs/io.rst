io
==

The input/output subpackage contains classes used to represent WFDB
objects, and functions to read, write, and download WFDB files. This page
describes each function and class. The :doc:`I/O guide <io-guide>` explains
how to use them, with examples. Everything here can also be imported from
``wfdb`` directly, as in ``wfdb.read_record``. The older functions and the
mutable ``Record`` and ``MultiRecord`` classes are described in
:doc:`legacy`.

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
    SourceSegment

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

.. autoclass:: SourceSegment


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
    merge_annotations
    show_annotation_labels
    show_annotation_classes
    Annotation

.. autofunction:: read_annotations

.. autofunction:: write_annotations

.. autofunction:: merge_annotations

.. autofunction:: show_annotation_labels

.. autofunction:: show_annotation_classes

.. autoclass:: Annotation
    :members: write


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
    list_databases
    dl_files

.. autofunction:: download_records

.. autofunction:: list_records

.. autofunction:: list_databases

.. autofunction:: dl_files
