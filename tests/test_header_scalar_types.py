"""Check NumPy scalar types accepted in WFDB header fields."""

import numpy as np

from wfdb import Record


def test_header_accepts_numpy_integer_and_floating_scalars():
    """Header validation accepts platform and precision-specific scalars."""
    record = Record(
        n_sig=1,
        fmt=["16"],
        file_name=["test.dat"],
        baseline=[np.uint8(0)],
        init_value=[np.uint32(5)],
        adc_gain=[np.float16(200)],
    )

    record.check_field("baseline")
    record.check_field("init_value")
    record.check_field("adc_gain")
