**Reduce memory use when writing format 212 signals**
  The writer now packs an unpaired last sample directly into the output.
  It also reuses contiguous little-endian 16-bit input in frame order.
