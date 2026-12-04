**Select and replace loaded RecordData values**
  ``RecordData.select`` copies a frame and channel selection from the current
  arrays, preserving source provenance. ``RecordData.with_values`` validates
  replacement arrays of the same kind and layout, including an explicit
  missing-sample policy for plain digital arrays. Both return independent
  results. ``select`` recomputes sample-dependent header fields when the
  selected data has enough calibration information. Writing a result of
  either edit method derives initial values and checksums from the values
  being saved.
