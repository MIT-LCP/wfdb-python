**Fix frame rounding from sequence numbers**
  ``split_segments`` could round a sample halfway between two frames down
  instead of up. With NumPy single-precision rates, it could also shift
  segments in long records or report that two samples shared a frame.
