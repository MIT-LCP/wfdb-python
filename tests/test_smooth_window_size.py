import numpy as np
import pytest

from wfdb.processing.basic import smooth


@pytest.mark.parametrize("window_size", [True, False, 1.5, "3", None])
def test_smooth_rejects_non_integer_window_size(window_size):
    with pytest.raises(TypeError, match="window_size must be an integer"):
        smooth(np.array([1.0, 2.0, 3.0]), window_size)


@pytest.mark.parametrize("window_size", [0, -1])
def test_smooth_rejects_non_positive_window_size(window_size):
    with pytest.raises(ValueError, match="window_size must be positive"):
        smooth(np.array([1.0, 2.0, 3.0]), window_size)


@pytest.mark.parametrize("window_size", [1, 3, np.int64(3)])
def test_smooth_accepts_positive_integer_window_size(window_size):
    result = smooth(np.array([1.0, 2.0, 3.0]), window_size)
    assert result.shape == (3,)
