Quick Start
===========

Install WFDB Python with the ``cloud`` extra, to read records from PhysioNet::

    pip install "wfdb[cloud]"

Read ten seconds of ECG from record 100 of the `MIT-BIH Arrhythmia Database
<https://physionet.org/content/mitdb/>`_:

.. code-block:: python

    import wfdb

    record = wfdb.read_record(
        "physionet://mitdb/1.0.0/100", layout="uniform", stop=3600
    )
    record.signals.values.shape  # (3600, 2): frames by channels
    record.metadata.fs  # 360
    [signal.name for signal in record.metadata.signals]  # ['MLII', 'V5']

``read_record`` returns a ``RecordData``, with the signal values in
``record.signals.values`` and their description in ``record.metadata``.
``layout="uniform"`` gives one value per channel per frame. Values are in
physical units, unless you pass ``kind="digital"`` for the stored integers.
For a record on disk, pass its path, such as ``"path/to/100"``.

Read the beat annotations of the same record, and plot them with the signals
(plotting needs the ``plot`` extra):

.. code-block:: python

    annotations = wfdb.read_annotations(
        "physionet://mitdb/1.0.0/100.atr", stop=3600
    )
    annotations.sample_indices[:3]  # array([ 18,  77, 370])
    annotations.symbols[:3]  # ['+', 'N', 'N']

    record.plot(annotation=annotations, plot_sym=True, title="Record 100")

Write the record with its annotations to a ``.wfdb`` archive, a single file
that holds the whole record, or write part of it to separate files:

.. code-block:: python

    wfdb.write_record("100.wfdb", record, annotations={"atr": annotations})

    selected = record.select(start=0, stop=1000, channels=[0])
    wfdb.write_record("100-lead-ii", selected)

Or write a new record from your own values:

.. code-block:: python

    import numpy as np

    values = np.array([0.0, 0.2, 0.0, -0.2])[:, None]
    wfdb.write_signals(
        "example", values, fs=250, kind="physical", formats="16",
        channel_names=["ECG"], units=["mV"],
    )

This writes ``example.hea`` and ``example.dat``. Before sharing records, check
them with ``wfdb check path/to/dataset``.

The :doc:`I/O guide <io-guide>` covers reading and writing in detail,
including multi-segment records, annotations, archives and remote sources.
:doc:`processing` has tools for resampling signals and detecting beats.
