**Read channel-defining headers with one function**
  ``read_channel_header(path)`` returns an immutable channel-defining header
  for single- and multi-segment records without loading samples. It uses the
  layout header for variable layout and the first non-gap segment for fixed
  layout, and returns ``None`` when all segments are gaps. This gives
  header-only callers one way to inspect signal names, units, and samples per
  frame across both record forms.
