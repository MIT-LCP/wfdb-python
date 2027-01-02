processing
==========

The processing subpackage contains signal-processing tools. The older names
of some arguments, such as ``sig`` for ``signal``, are listed in
:doc:`migration`, and the deprecated ``sigavg`` in :doc:`legacy`.

.. py:module:: wfdb.processing

.. contents:: On this page
    :local:
    :depth: 1

Basic Utility
-------------

Basic signal processing functions

.. autofunction:: resample_ann

.. autofunction:: resample_sig

.. autofunction:: resample_singlechan

.. autofunction:: resample_multichan

.. autofunction:: normalize_bound

.. autofunction:: get_filter_gain

Heart Rate
----------

.. autofunction:: compute_hr

.. autofunction:: calc_rr

.. autofunction:: calc_mean_hr

.. autofunction:: ann2rr

.. autofunction:: rr2ann


Peaks
-----

.. autofunction:: find_peaks

.. autofunction:: find_local_peaks

.. autofunction:: correct_peaks

.. autofunction:: correct_beats

Wave Delineation
----------------

.. autofunction:: delineate

Averaging Beats
---------------

.. autofunction:: average_beats

.. autoclass:: AverageBeat

QRS Detectors
-------------

.. autoclass:: XQRS

.. autofunction:: xqrs_detect

.. autofunction:: gqrs_detect


Blood Pressure Pulse Detectors
------------------------------

.. autofunction:: wabp_detect


Annotation Evaluators
---------------------

.. autoclass:: Comparator

.. autofunction:: compare_annotations

.. autofunction:: benchmark_mitdb


Beat-by-beat Comparison
-----------------------

.. warning::

    These functions are a development feature. They compare annotation
    files as the ``bxb`` and ``sumstats`` programs of the WFDB Software
    Package do, and were written from the ANSI/AAMI EC57 standard and the
    documentation of those programs, without reference to their source code.
    Their interface may change, and results should be checked against
    ``bxb`` before they are used for reporting.

.. autofunction:: bxb

.. autofunction:: bxb_record

.. autofunction:: sumstats

.. autoclass:: BxbResult
    :members: count, matrix, statistics, rms_rr_error, shutdown_seconds,
              report, line_columns, lines


Signal Delay
------------

.. autofunction:: signal_delay

.. autofunction:: signal_delay_record

.. autoclass:: SignalDelay


Signal Quality
--------------

.. autofunction:: signal_quality

.. autoclass:: SignalQuality

.. autoclass:: QualityInterval
