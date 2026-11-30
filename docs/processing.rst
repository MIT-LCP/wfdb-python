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


Basic Utility
-------------

Basic signal processing functions

.. automodule:: wfdb.processing
    :members: resample_ann, resample_sig, resample_singlechan,
              resample_multichan, normalize_bound, get_filter_gain

Heart Rate
----------

.. automodule:: wfdb.processing
    :no-index:
    :members: compute_hr, calc_rr, calc_mean_hr, ann2rr, rr2ann


Peaks
-----

.. automodule:: wfdb.processing
    :no-index:
    :members: find_peaks, find_local_peaks, correct_peaks

Filters
-------

.. automodule:: wfdb.processing
    :no-index:
    :members: sigavg

QRS Detectors
-------------

.. automodule:: wfdb.processing
    :no-index:
    :members: XQRS, xqrs_detect, gqrs_detect


Annotation Evaluators
---------------------

.. automodule:: wfdb.processing
    :no-index:
    :members: Comparator, compare_annotations, benchmark_mitdb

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

.. automodule:: wfdb.processing
    :no-index:
    :members: bxb, bxb_record, sumstats

.. autoclass:: wfdb.processing.BxbResult
    :members: count, matrix, statistics, rms_rr_error, shutdown_seconds,
              report, line_columns, lines
