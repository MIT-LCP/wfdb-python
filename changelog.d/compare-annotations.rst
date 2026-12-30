**Faster annotation comparisons**
  ``processing.compare_annotations`` now finds nearest detections in batches
  for common integer sample arrays. It keeps the existing matching order
  when several references compete for a detection.
