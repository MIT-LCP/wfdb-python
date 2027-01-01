**Use less memory when reading selected channels**

  When reading a subset of channels from an interleaved signal file in
  format 16, 61 or 32 without skew, ``read_record`` now reads frames in
  blocks and retains only the requested channels.
