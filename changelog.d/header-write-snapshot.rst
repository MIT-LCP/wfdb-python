Give clear channel-count errors for mismatched per-channel header fields instead
of an index error. Uniform ``wrheader`` calls also ignore an unused
``samps_per_frame`` field, as they do when that field is well formed.
