**Write annotation files with no events**

``write_annotations`` and ``Annotation.write`` now accept an empty annotation,
including an empty result from ``merge_annotations``. The file can retain its
sampling frequency and custom label definitions. The shared legacy
``Annotation.wrann`` writer accepts empty annotations too.
