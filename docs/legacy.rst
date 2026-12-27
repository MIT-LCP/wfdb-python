Legacy API
==========

These are the older functions and classes of WFDB Python, many named after the
programs of WFDB C. They still work, and those with a newer replacement emit a
``DeprecationWarning`` that names it. New code should use the functions in
:doc:`io` and :doc:`processing`. :doc:`migration` maps each name to its
replacement, and lists the differences in behaviour.

.. currentmodule:: wfdb.io

.. contents:: On this page
    :local:
    :depth: 1


Records
-------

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

.. autoclass:: SegmentView


Annotations
-----------

.. autosummary::

    rdann
    wrann
    mrgann
    show_ann_labels
    show_ann_classes
    Annotation.wrann

.. autofunction:: rdann

.. autofunction:: wrann

.. autofunction:: mrgann

.. autofunction:: show_ann_labels

.. autofunction:: show_ann_classes

.. automethod:: Annotation.wrann


Downloading
-----------

.. autosummary::

    dl_database
    get_dbs
    get_record_list
    set_db_index_url

.. autofunction:: dl_database

.. autofunction:: get_dbs

.. autofunction:: get_record_list

.. autofunction:: set_db_index_url


Processing
----------

.. currentmodule:: wfdb.processing

.. autosummary::

    sigavg

.. autofunction:: sigavg
