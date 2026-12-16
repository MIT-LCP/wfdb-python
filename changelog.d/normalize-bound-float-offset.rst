**Preserve small variations when normalizing floating-point signals**
  ``processing.normalize_bound`` no longer loses differences between nearby
  floating-point samples with a common offset. The signal extrema now map to
  the requested bounds even when their midpoint cannot be represented.
