**Make Record and MultiRecord write helpers private**
  Internal read and write steps now have leading-underscore names. Their former
  names still work but issue a ``DeprecationWarning`` when called by user code.
  Methods for preparing records, writing headers, calculating calibration and
  checksums, and smoothing expanded signals remain public.
