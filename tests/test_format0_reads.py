"""Format 0 declares a signal without a data file or valid samples."""

import numpy as np
import pytest

import wfdb


def _make_record(tmp_path, *, mixed=False):
    """Write a format 0 header, optionally with an ordinary signal beside it."""
    n_sig = 2 if mixed else 1
    lines = [f"null {n_sig} 250 4", "~ 0 200/mV 12 0 0 0 0 absent"]
    if mixed:
        (tmp_path / "present.dat").write_bytes(
            np.array([1, 2, 3, 4], dtype="<i2").tobytes()
        )
        lines.append("present.dat 16 200/mV 12 0 1 10 0 present")
    (tmp_path / "null.hea").write_text("\n".join(lines) + "\n")
    assert not (tmp_path / "~").exists()
    return tmp_path / "null"


@pytest.mark.parametrize("layout", ["uniform", "expanded"])
@pytest.mark.parametrize("kind", ["digital", "physical"])
@pytest.mark.parametrize("mixed", [False, True])
def test_modern_format0_reads(tmp_path, layout, kind, mixed):
    """The null channel is missing while a real channel stays readable."""
    path = _make_record(tmp_path, mixed=mixed)
    record = wfdb.read_record(path, kind=kind, layout=layout, start=1, stop=3)
    values = record.signals.values
    null = values[:, 0] if layout == "uniform" else values[0]
    if kind == "digital":
        np.testing.assert_array_equal(np.ma.getmaskarray(null), [True, True])
    else:
        assert np.isnan(null).all()
    if mixed:
        present = values[:, 1] if layout == "uniform" else values[1]
        expected = [2, 3] if kind == "digital" else [2 / 200, 3 / 200]
        np.testing.assert_array_equal(present, expected)
    assert not (tmp_path / "~").exists()


@pytest.mark.parametrize("smooth_frames", [False, True])
@pytest.mark.parametrize("mixed", [False, True])
def test_legacy_format0_read(tmp_path, smooth_frames, mixed):
    """Physical legacy reads yield NaN; digital reads name the null signal."""
    path = _make_record(tmp_path, mixed=mixed)
    physical = wfdb.rdrecord(path, physical=True, smooth_frames=smooth_frames)
    null = physical.p_signal[:, 0] if smooth_frames else physical.e_p_signal[0]
    assert np.isnan(null).all()
    if mixed:
        present = physical.p_signal[:, 1] if smooth_frames else physical.e_p_signal[1]
        np.testing.assert_array_equal(present, np.array([1, 2, 3, 4]) / 200)
    with pytest.raises(ValueError, match='absent.*read_record.*kind="digital"'):
        wfdb.rdrecord(path, physical=False, smooth_frames=smooth_frames)


@pytest.mark.parametrize("kind", ["digital", "physical"])
@pytest.mark.parametrize("layout", ["uniform", "expanded"])
def test_format0_in_segmented_reads(tmp_path, kind, layout):
    """Combined and separate segment reads keep the null channel missing."""
    _make_record(tmp_path, mixed=True)
    (tmp_path / "multi.hea").write_text("multi/1 2 250 4\nnull 4\n")
    combined = wfdb.read_record(tmp_path / "multi", kind=kind, layout=layout)
    parts = wfdb.read_segments(tmp_path / "multi", kind=kind, layout=layout)
    for record in (combined, parts.segments[0].data):
        values = record.signals.values
        null = values[:, 0] if layout == "uniform" else values[0]
        present = values[:, 1] if layout == "uniform" else values[1]
        if kind == "digital":
            assert np.ma.getmaskarray(null).all()
            np.testing.assert_array_equal(present, [1, 2, 3, 4])
        else:
            assert np.isnan(null).all()
            np.testing.assert_array_equal(present, np.array([1, 2, 3, 4]) / 200)
