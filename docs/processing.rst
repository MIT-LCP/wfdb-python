processing
==========

The processing subpackage contains signal-processing tools.

The processing APIs that take a ``sig`` argument now accept ``signal=``:
``normalize_bound``, ``smooth``, ``find_peaks``, ``find_local_peaks``,
``correct_peaks``, ``shift_peaks``, ``XQRS``, ``xqrs_detect``, and
``gqrs_detect``. Existing positional calls and ``sig=`` keep working.
``correct_peaks`` and ``shift_peaks`` also accept ``peak_indices=`` for
``peak_inds=``. ``compute_hr`` accepts ``qrs_indices=`` and ``n_samples=``;
``calc_rr`` accepts ``qrs_locations=``; ``bxb`` accepts ``n_frames=`` for the
record's base-frame length. ``gqrs_detect`` accepts ``digital_signal=`` for
``d_sig=``. ``XQRS.signal`` and ``XQRS.qrs_indices`` alias its input signal
and detected indices. Supplying both spellings of one argument raises
``TypeError``.

``calc_rr`` uses ``qrs_locations`` because its input may be in samples or
seconds, depending on ``qrs_units``. ``compute_hr`` always takes sample
indices, so it uses ``qrs_indices``.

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

Filters
-------

.. autofunction:: sigavg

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

``Comparitor`` remains an alias for ``Comparator`` for existing code.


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


Signal Quality
--------------

.. autofunction:: signal_quality

.. autoclass:: SignalQuality

.. autoclass:: QualityInterval
