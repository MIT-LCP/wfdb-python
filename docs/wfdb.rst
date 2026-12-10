wfdb
====

These core components are accessible by importing the `wfdb` package
directly, as well as from their respective subpackages.


WFDB Records
---------------

.. automodule:: wfdb
    :members: rdrecord, rdheader, rdsamp, wrsamp, sampfreq, signame, wfdbdesc,
              wfdbtime

.. autoclass:: wfdb.Record
    :members: get_frame_number, get_elapsed_time, get_absolute_time,
              wrsamp, adc, dac, to_dataframe

.. autoclass:: wfdb.MultiRecord
    :members: get_frame_number, get_elapsed_time, get_absolute_time,
              wrsamp, multi_to_single, contained_ranges, contained_combined_ranges


WFDB Annotations
----------------

.. automodule:: wfdb
    :no-index:
    :members: rdann, wrann, show_annotation_labels,
              show_annotation_classes, merge_annotations, mrgann,
              show_ann_labels, show_ann_classes

.. autoclass:: wfdb.Annotation
    :members: wrann


Downloading
-----------

.. automodule:: wfdb
    :no-index:
    :members: download_records, list_records, dl_files, dl_database,
              list_databases, get_dbs, get_record_list, set_db_index_url


Plotting
--------

.. automodule:: wfdb
    :no-index:
    :members: plot_items, plot_wfdb, plot_all_records
