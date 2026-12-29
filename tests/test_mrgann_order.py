"""Order of simultaneous annotations in the legacy annotation merge function."""

import numpy as np
import pytest

import wfdb


@pytest.fixture
def paths(tmp_path):
    """Write two annotation files that each have 50 annotations at one sample."""
    paths = []
    for extension, first_num in (("one", 0), ("two", 50)):
        annotation = wfdb.Annotation(
            record_name="rec",
            extension=extension,
            sample=np.full(50, 100),
            symbol=["N"] * 50,
            num=np.arange(first_num, first_num + 50),
            aux_note=[f"{extension}-{i}" for i in range(50)],
            fs=250,
        )
        path = tmp_path / f"rec.{extension}"
        wfdb.write_annotations(path, annotation)
        paths.append(path)
    return paths


@pytest.mark.parametrize(
    ("options", "expected"),
    [
        ({"merge_method": "combine"}, range(100)),
        ({"merge_method": "delete", "start_ann": 200, "end_ann": 300}, range(100)),
        ({"merge_method": "replace1"}, range(50, 100)),
        ({"merge_method": "replace2"}, range(50)),
    ],
)
def test_mrgann_keeps_order_of_simultaneous_annotations(paths, options, expected):
    """Ties keep their order in each file, and the first file goes first."""
    merged = wfdb.mrgann(*paths, **options)  # noqa: TID251

    np.testing.assert_array_equal(merged.sample, np.full(len(expected), 100))
    np.testing.assert_array_equal(merged.num, expected)
    notes = [f"one-{i}" for i in range(50)] + [f"two-{i}" for i in range(50)]
    assert merged.aux_note == [notes[i] for i in expected]


def test_mrgann_combine_matches_merge_annotations(paths):
    """The legacy function orders ties like its replacement."""
    merged = wfdb.mrgann(*paths)  # noqa: TID251
    expected = wfdb.merge_annotations(*map(wfdb.read_annotations, paths))

    np.testing.assert_array_equal(merged.sample, expected.sample)
    np.testing.assert_array_equal(merged.num, expected.num)
    assert merged.aux_note == expected.aux_note
