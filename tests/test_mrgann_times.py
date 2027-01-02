"""Start and end times of the legacy annotation merge function."""

import numpy as np
import pytest

import wfdb


@pytest.fixture
def paths(tmp_path):
    """Write two annotation files with events near 0.29 and 3700 seconds."""
    paths = []
    for extension, samples in (("one", [28, 29, 30]), ("two", [369999, 370000])):
        path = tmp_path / f"rec.{extension}"
        annotation = wfdb.Annotation(
            record_name="rec",
            extension=extension,
            sample=np.array(samples),
            symbol=["N"] * len(samples),
            fs=100,
        )
        wfdb.write_annotations(path, annotation)
        paths.append(path)
    return paths


@pytest.mark.parametrize("time", [0.29, "0.29", "0:0.29", "0:00:00.29"])
def test_mrgann_rounds_times_to_the_nearest_sample(paths, time):
    """0.29 * 100 is slightly less than 29 in floating point."""
    started = wfdb.mrgann(*paths, start_ann=time)  # noqa: TID251
    assert started.sample.tolist() == [29, 30, 369999, 370000]

    ended = wfdb.mrgann(*paths, end_ann=time)  # noqa: TID251
    assert ended.sample.tolist() == [28, 29]


@pytest.mark.parametrize("time", [3700.0, "3700", "1:01:40"])
def test_mrgann_accepts_times_of_an_hour_or_more(paths, time):
    """Every way to write 3700 seconds gives the same start."""
    merged = wfdb.mrgann(*paths, start_ann=time)  # noqa: TID251
    assert merged.sample.tolist() == [370000]
