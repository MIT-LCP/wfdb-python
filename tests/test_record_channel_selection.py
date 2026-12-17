"""Channel selection keeps the current per-channel fields aligned."""

import pytest

import wfdb
from tests._legacy_reader import read_mutable_record
from wfdb.io import _header


def test_current_channel_view_reflects_in_place_edits():
    """A later view sees a list edit without retaining an earlier copy."""
    record = read_mutable_record(
        "sample-data/100skew", layout="uniform", stop=8, kind="digital"
    )
    before = _header._capture_signal_fields(record, _header.SIGNAL_SPECS.index)

    record.sig_name[0] = "edited"
    after = _header._capture_signal_fields(record, _header.SIGNAL_SPECS.index)

    assert before.channels[0].sig_name == "MLII"
    assert after.channels[0].sig_name == "edited"
    assert before.channels[0].file_name == after.channels[0].file_name


def test_current_channel_view_rejects_misaligned_fields():
    """A channel view cannot silently drop a shortened parallel field."""
    record = read_mutable_record(
        "sample-data/100", layout="uniform", stop=8, kind="digital"
    )
    record.sig_name = record.sig_name[:1]

    with pytest.raises(ValueError, match="sig_name must have 2 channel entries"):
        _header._capture_signal_fields(record, _header.SIGNAL_SPECS.index)


def test_selection_keeps_shared_file_and_skew_with_each_channel():
    """Reordering channels carries their file references and skew together."""
    selected = read_mutable_record(
        "sample-data/100skew", layout="uniform", stop=8, channels=[1, 0], kind="digital"
    )

    assert selected.sig_name == ["V5", "MLII"]
    assert selected.file_name == ["100.dat", "100.dat"]
    assert selected.skew == [3, None]
    assert selected.n_sig == selected.d_signal.shape[1] == 2


def test_expanded_selection_keeps_samples_per_frame_with_each_channel():
    """Reordering expanded channels preserves their different frame widths."""
    selected = read_mutable_record(
        "sample-data/test01_00s_frame",
        stop=4,
        channels=[1, 0],
        kind="digital",
        layout="expanded",
    )

    assert selected.sig_name == ["ECG_2", "ECG_1"]
    assert selected.samps_per_frame == [2, 1]
    assert [len(values) for values in selected.e_d_signal] == [8, 4]


def test_variable_layout_selection_projects_layout_header_channels():
    """The selected layout segment retains aligned null-signal fields."""
    selected = read_mutable_record(
        "sample-data/multi-segment/p000878/p000878-2137-10-26-16-57",
        layout="uniform",
        stop=100,
        channels=[1, 0],
        kind="digital",
        combine_segments=False,
    )

    assert isinstance(selected, wfdb.MultiRecord)
    assert selected.layout == "variable"
    layout = selected.segments[0]
    assert layout.sig_name == ["II", "PLETH"]
    assert layout.file_name == ["~", "~"]
    assert layout.fmt == ["0", "0"]
    assert layout.n_sig == selected.n_sig == 2


MULTI_SEGMENT = "sample-data/multi-segment/p000878/p000878-2137-10-26-16-57"


@pytest.mark.parametrize(
    "path, selection",
    [
        ("sample-data/100", {"channels": [0, 0]}),
        ("sample-data/100", {"channels": [1, 0, 1]}),
        ("sample-data/100", {"channel_names": ["V5", "V5"]}),
        (MULTI_SEGMENT, {"channels": [0, 0]}),
        (MULTI_SEGMENT, {"channels": [1, 0, 1]}),
        (MULTI_SEGMENT, {"channel_names": ["II", "II"]}),
    ],
)
@pytest.mark.parametrize("physical", [True, False])
def test_legacy_reader_rejects_repeated_channels(path, selection, physical):
    """Asking rdrecord for one channel twice raises a clear error."""
    (argument,) = selection
    with pytest.raises(ValueError, match=f"^{argument} must not contain duplicates"):
        wfdb.rdrecord(path, sampto=100, physical=physical, **selection)


def test_rdsamp_rejects_repeated_channels():
    """rdsamp shares the duplicate check with rdrecord."""
    with pytest.raises(ValueError, match="^channels must not contain duplicates"):
        wfdb.rdsamp("sample-data/100", sampto=100, channels=[1, 1])
