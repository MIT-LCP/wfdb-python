"""Correctly spelled comparator class and legacy alias."""

import pickle

import numpy as np

from wfdb import processing
from wfdb.processing.evaluate import Comparator, Comparitor


def test_comparator_and_comparitor_are_the_same_class():
    assert processing.Comparator is processing.Comparitor
    assert Comparator is Comparitor is processing.Comparator
    assert Comparator.__name__ == "Comparator"


def test_compare_annotations_returns_comparator():
    result = processing.compare_annotations(
        ref_sample=np.array([10, 20]),
        test_sample=np.array([11, 19]),
        window_width=2,
    )
    assert type(result) is Comparator
    assert result.tp == 2


def test_new_and_old_pickle_paths_resolve():
    instance = Comparator(np.array([10]), np.array([10]), 1)
    assert type(pickle.loads(pickle.dumps(instance))) is Comparator

    # Protocol 0 GLOBAL represents the module and class path used by old pickles.
    legacy_class = pickle.loads(b"cwfdb.processing.evaluate\nComparitor\n.")
    assert legacy_class is Comparator
