Add ``Record.declare_signal_alignment`` for replacement signal values. A
caller can declare raw values with source skew or already aligned values
before writing, without changing the array or the public ``skew`` list.
