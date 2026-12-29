"""Peak correction near the ends of signals with an offset."""

import numpy as np
import pytest

from wfdb import processing


@pytest.mark.parametrize("peak_dir", ["up", "down", "both", "compare"])
@pytest.mark.parametrize("offset", [-80, 80, 1000])
def test_offset_does_not_move_peaks(peak_dir, offset):
    peaks = np.array([12, 100, 187])
    distance = np.abs(np.arange(200)[:, np.newaxis] - peaks).min(axis=1)
    signal = np.maximum(5.0 - distance, 0)
    if peak_dir == "down":
        signal = -signal

    corrected = processing.correct_peaks(signal + offset, peaks + 2, 10, 50, peak_dir)

    np.testing.assert_array_equal(corrected, peaks)
