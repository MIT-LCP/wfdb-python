"""Time conversions shared by signal processing and I/O."""

import numpy as np


def timedelta64_seconds(value, name):
    """Convert a NumPy time difference with a fixed-length unit to seconds."""
    unit, step = np.datetime_data(value.dtype)
    if unit in ("Y", "M", "generic"):
        raise ValueError(f"{name} must be a duration with a fixed-length unit")
    if np.isnat(value):
        raise ValueError(f"{name} must not be missing")
    # Convert one tick, then scale with Python integers to avoid overflow.
    # Use milliseconds because NumPy's seconds-to-attoseconds ratio can overflow.
    count = int(value.view(np.int64)) * step
    tick = np.timedelta64(1, unit)
    ms = np.timedelta64(1, "ms")
    if tick >= ms:
        return count * int(tick // ms) / 1000
    return count / (1000 * int(ms // tick))
