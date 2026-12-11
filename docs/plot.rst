plot
----

Plotting needs Matplotlib, which is installed with the ``plot`` extra
(``pip install "wfdb[plot]"``).

``RecordData.plot(...)`` plots the result of ``read_record`` directly, with
optional annotations. ``plot_wfdb`` accepts both modern ``RecordData`` and
legacy ``Record`` objects.

``SegmentedRecordData.plot(...)`` plots every loaded segment on one figure.
Use ``read_segments(path, layout="uniform").plot()`` to show the original
segment boundaries and shaded ``~`` gaps without reading the files again.
The x axis uses positions in the master record, including when reading only
a window. For expanded reads, each channel's samples are positioned using
its samples per frame. Plot an individual segment with
``segments.segments[index].data.plot()`` when its ``data`` is not ``None``.

.. automodule:: wfdb.plot
    :members: plot_items, plot_wfdb, plot_all_records
