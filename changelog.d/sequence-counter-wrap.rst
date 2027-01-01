**Reject backward jumps across integer limits**
  ``split_segments`` now rejects decreasing sequence numbers even when the
  difference wraps to a positive interval. It also reports when the elapsed
  ticks exceed the range of a signed 64-bit offset.
