Reject a changed nonzero skew after reading with ``ignore_skew=True``. Such a
write could previously produce a record without the samples needed for its
declared skew. Replacement signal arrays are assumed to retain the loaded
values' alignment, so filtering and trimming continue to work.
Manually selected channel subsets can keep source skew in its original order.
