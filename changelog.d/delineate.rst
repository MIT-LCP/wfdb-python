**Find P, QRS and T wave boundaries with delineate**
  ``processing.delineate`` takes a single-lead ECG and its QRS locations, and
  returns an annotation with the onset, peak and end of the P wave, QRS
  complex and T wave of each beat, in the conventions of ``ecgpuwave``. It
  uses the wavelet-based method of Martinez et al. (2004). On the QT
  Database, its errors against the manual annotations are similar to those of
  ``ecgpuwave``.
