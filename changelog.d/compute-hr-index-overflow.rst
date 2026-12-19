**Prevent index overflow in compute_hr**
  ``compute_hr`` now places heart rates at the correct samples when a QRS
  index is the largest value of its NumPy integer type.
