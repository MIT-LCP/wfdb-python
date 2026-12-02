Reject writes that retain skew after replacing the loaded signal arrays, or
assign a different nonzero skew after reading with ``ignore_skew=True``. Both
cases could previously produce incorrectly aligned or unreadable records.
