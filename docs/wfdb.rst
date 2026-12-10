wfdb
====

These core components are accessible by importing the `wfdb` package
directly, as well as from their respective subpackages.

.. py:module:: wfdb

.. contents:: On this page
    :local:
    :depth: 1


WFDB Records
------------

.. autofunction:: rdrecord

.. autofunction:: rdheader

.. autofunction:: rdsamp

.. autofunction:: wrsamp

.. autofunction:: sampfreq

.. autofunction:: signame

.. autofunction:: wfdbdesc

.. autofunction:: wfdbtime

.. py:class:: Record

    The same class as :class:`wfdb.io.Record`, where it is described in full.

    .. py:method:: get_frame_number

        See :meth:`wfdb.io.Record.get_frame_number`.

    .. py:method:: get_elapsed_time

        See :meth:`wfdb.io.Record.get_elapsed_time`.

    .. py:method:: get_absolute_time

        See :meth:`wfdb.io.Record.get_absolute_time`.

    .. py:method:: wrsamp

        See :meth:`wfdb.io.Record.wrsamp`.

    .. py:method:: adc

        See :meth:`wfdb.io.Record.adc`.

    .. py:method:: dac

        See :meth:`wfdb.io.Record.dac`.

    .. py:method:: to_dataframe

        See :meth:`wfdb.io.Record.to_dataframe`.

.. py:class:: MultiRecord

    The same class as :class:`wfdb.io.MultiRecord`, where it is described in
    full.

    .. py:method:: get_frame_number

        See :meth:`wfdb.io.MultiRecord.get_frame_number`.

    .. py:method:: get_elapsed_time

        See :meth:`wfdb.io.MultiRecord.get_elapsed_time`.

    .. py:method:: get_absolute_time

        See :meth:`wfdb.io.MultiRecord.get_absolute_time`.

    .. py:method:: wrsamp

        See :meth:`wfdb.io.MultiRecord.wrsamp`.

    .. py:method:: multi_to_single

        See :meth:`wfdb.io.MultiRecord.multi_to_single`.

    .. py:method:: contained_ranges

        See :meth:`wfdb.io.MultiRecord.contained_ranges`.

    .. py:method:: contained_combined_ranges

        See :meth:`wfdb.io.MultiRecord.contained_combined_ranges`.


WFDB Annotations
----------------

.. autofunction:: rdann

.. autofunction:: wrann

.. autofunction:: show_annotation_labels

.. autofunction:: show_annotation_classes

.. autofunction:: merge_annotations

.. autofunction:: mrgann

.. autofunction:: show_ann_labels

.. autofunction:: show_ann_classes

.. py:class:: Annotation

    The same class as :class:`wfdb.io.Annotation`, where it is described in
    full.

    .. py:method:: wrann

        See :meth:`wfdb.io.Annotation.wrann`.


Downloading
-----------

.. autofunction:: download_records

.. autofunction:: list_records

.. autofunction:: dl_files

.. autofunction:: dl_database

.. autofunction:: list_databases

.. autofunction:: get_dbs

.. autofunction:: get_record_list

.. autofunction:: set_db_index_url


Plotting
--------

.. autofunction:: plot_items

.. autofunction:: plot_wfdb

.. autofunction:: plot_all_records
