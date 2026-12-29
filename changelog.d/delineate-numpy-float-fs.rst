**Fix `delineate` with a NumPy float sampling frequency**
    ``delineate`` now accepts a NumPy ``float32`` or ``float16`` sampling
    frequency, as its docstring says, instead of raising ``TypeError``.
