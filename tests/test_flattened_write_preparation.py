"""Flattened write preparation keeps the 5.17.0 format and marker rules."""

import numpy as np
import pytest

import wfdb
from tests._legacy_reader import read_mutable_record
from wfdb.io import _signal
from wfdb.io.record import Record, _flattened_write_fields


def _read_flattened(path, *, reader, kind, layout, start=0, stop=None):
    """Read a multi-segment window as a flattened legacy Record."""
    if reader == "to_legacy_record":
        return wfdb.read_record(
            path,
            start=start,
            stop=stop,
            kind=kind,
            layout=layout,
        ).to_legacy_record()
    if reader == "read_mutable_record":
        return read_mutable_record(
            path,
            start=start,
            stop=stop,
            kind=kind,
            layout=layout,
        )
    raise ValueError(f"Unexpected reader: {reader}")


def _write_with(writer, destination, record):
    """Write a Record through either the top-level function or Record.write."""
    if writer == "function":
        assert wfdb.write_record(destination, record) is None
    elif writer == "method":
        assert record.write(destination) is None
    else:
        raise ValueError(f"Unexpected writer: {writer}")


def _snapshot_record(record, *, kind, layout):
    """Capture mutable metadata and signal arrays before writing."""
    fields = {}
    for name in (
        "fmt",
        "adc_res",
        "units",
        "file_name",
        "source_segments",
        "adc_gain",
        "baseline",
        "sig_name",
    ):
        value = getattr(record, name)
        fields[name] = value.copy() if isinstance(value, list) else value
    signal_attr = ("e_" if layout == "expanded" else "") + (
        "p_signal" if kind == "physical" else "d_signal"
    )
    values = getattr(record, signal_attr)
    copied = (
        [channel.copy() for channel in values]
        if layout == "expanded"
        else values.copy()
    )
    return fields, signal_attr, copied


def _assert_record_unchanged(record, snapshot):
    """Check that writing did not mutate the source Record fields or arrays."""
    fields, signal_attr, copied = snapshot
    for name, expected in fields.items():
        assert getattr(record, name) == expected
    actual = getattr(record, signal_attr)
    if isinstance(copied, list):
        assert len(actual) == len(copied)
        for after, before in zip(actual, copied):
            np.testing.assert_array_equal(after, before)
    else:
        np.testing.assert_array_equal(actual, copied)


def assert_flattened_round_trip(destination, record, *, kind, layout):
    """Check written header defaults, record check, and round-trip values."""
    assert wfdb.check_record(str(destination)) == []
    header = wfdb.read_header(destination)
    assert [signal.format for signal in header.signals] == ["32"] * record.n_sig
    assert [signal.adc_res for signal in header.signals] == [32] * record.n_sig

    reread = wfdb.read_record(destination, kind=kind, layout=layout)
    if kind == "physical":
        expected_channels = (
            record.e_p_signal if layout == "expanded" else record.p_signal.T
        )
        actual_channels = (
            reread.signals.values if layout == "expanded" else reread.signals.values.T
        )
        for expected, actual, signal in zip(
            expected_channels, actual_channels, reread.metadata.signals
        ):
            np.testing.assert_array_equal(np.isnan(actual), np.isnan(expected))
            valid = ~np.isnan(expected)
            if np.any(valid):
                np.testing.assert_allclose(
                    actual[valid],
                    expected[valid],
                    atol=0.5 / signal.adc_gain,
                    rtol=0,
                )
        return

    expected_channels = record.e_d_signal if layout == "expanded" else record.d_signal.T
    actual_channels = (
        reread.signals.values if layout == "expanded" else reread.signals.values.T
    )
    source_formats = record.fmt if record.fmt is not None else [None] * record.n_sig
    for expected, actual, fmt in zip(
        expected_channels, actual_channels, source_formats
    ):
        marker = (
            _signal._digi_nan(fmt) if fmt is not None else np.iinfo(expected.dtype).min
        )
        expected_mask = (
            expected == marker
            if marker is not None
            else np.zeros(expected.shape, dtype=bool)
        )
        actual_mask = np.ma.getmaskarray(actual)
        np.testing.assert_array_equal(actual_mask, expected_mask)
        valid = ~expected_mask
        if np.any(valid):
            np.testing.assert_array_equal(actual.data[valid], expected[valid])


def test_mixed_file_formats_recode_missing_markers_without_mutating_values():
    """Channels sharing a file use format 32 and its missing marker."""
    digital = np.array([[-32768, -2048], [1, 2]], dtype=np.int16)
    fields = _flattened_write_fields(
        n_sig=2,
        units=["mV", None],
        formats=["16", "212"],
        file_names=["shared.dat", "shared.dat"],
        gains=[200.0, None],
        baselines=[0, None],
        digital=digital,
        physical=None,
        expanded=False,
    )

    assert fields.units == ["mV", "NU"]
    assert fields.formats == ["32", "32"]
    assert fields.gains == [200.0, 1.0]
    assert fields.baselines == [0, 0]
    assert not fields.needs_calibration
    np.testing.assert_array_equal(fields.digital, [[-(2**31), -(2**31)], [1, 2]])
    np.testing.assert_array_equal(digital, [[-32768, -2048], [1, 2]])


def test_incomplete_physical_fields_request_format_32_calibration():
    """Physical values are calibrated after the target format is selected."""
    fields = _flattened_write_fields(
        n_sig=2,
        units=["mV", "mV"],
        formats=[None, "16"],
        file_names=["a.dat", "b.dat"],
        gains=[None, 200.0],
        baselines=[None, 0],
        digital=None,
        physical=np.array([[0.0, 1.0], [0.1, 1.1]]),
        expanded=False,
    )

    assert fields.formats == ["32", "32"]
    assert fields.needs_calibration


def test_modern_flattened_write_does_not_call_record_preparation(tmp_path, monkeypatch):
    """The model no longer borrows Record's flattened-write method."""

    def unexpected_preparation(*_args, **_kwargs):
        pytest.fail("called Record._prepare_flattened_write")

    monkeypatch.setattr(Record, "_prepare_flattened_write", unexpected_preparation)
    record = read_mutable_record(
        "sample-data/multi-segment/041s/041s",
        kind="digital",
        layout="uniform",
        stop=8,
    )
    wfdb.write_record(tmp_path / "copy", record, signal_alignment="aligned")
    assert (tmp_path / "copy.hea").exists()


@pytest.mark.parametrize(
    ("path", "start", "stop"),
    [
        ("sample-data/multi-segment/p000878/p000878-2137-10-26-16-57", 3750, 3770),
        ("sample-data/multi-segment/p000878/p000878-2137-10-26-16-57", 3700, 3800),
        ("sample-data/multi-segment/s25047/s25047-2704-05-04-10-44", 25735, 25750),
        ("sample-data/multi-segment/s00001/s00001-2896-10-09-01-56", 0, 10),
    ],
)
@pytest.mark.parametrize("reader", ["to_legacy_record", "read_mutable_record"])
@pytest.mark.parametrize("kind", ["physical", "digital"])
@pytest.mark.parametrize("layout", ["uniform", "expanded"])
def test_flattened_missing_channel_round_trip(
    tmp_path, path, start, stop, reader, kind, layout
):
    """Flattened records with absent channels round-trip to local and .wfdb."""
    record = _read_flattened(
        path, reader=reader, kind=kind, layout=layout, start=start, stop=stop
    )
    assert None in record.fmt
    if path.endswith("s00001-2896-10-09-01-56"):
        assert record.fmt == [None] * 4
        if reader == "read_mutable_record" or kind == "physical":
            assert record.units == [None] * 4

    snapshot = _snapshot_record(record, kind=kind, layout=layout)
    local_dest = tmp_path / "out"
    archive_dest = tmp_path / "out.wfdb"

    _write_with("function", local_dest, record)
    assert_flattened_round_trip(local_dest, record, kind=kind, layout=layout)
    _assert_record_unchanged(record, snapshot)

    _write_with("method", archive_dest, record)
    assert_flattened_round_trip(archive_dest, record, kind=kind, layout=layout)
    _assert_record_unchanged(record, snapshot)


@pytest.mark.parametrize("writer", ["function", "method"])
@pytest.mark.parametrize("archive", [False, True])
@pytest.mark.parametrize("kind", ["physical", "digital"])
@pytest.mark.parametrize("layout", ["uniform", "expanded"])
def test_flattened_writer_and_destination_combinations(
    tmp_path, writer, archive, kind, layout
):
    """Both writers support local stems and .wfdb archives with missing channels."""
    path = "sample-data/multi-segment/p000878/p000878-2137-10-26-16-57"
    record = _read_flattened(
        path,
        reader="to_legacy_record",
        kind=kind,
        layout=layout,
        start=3700,
        stop=3800,
    )
    snapshot = _snapshot_record(record, kind=kind, layout=layout)
    destination = tmp_path / ("out.wfdb" if archive else "out")

    _write_with(writer, destination, record)

    assert_flattened_round_trip(destination, record, kind=kind, layout=layout)
    _assert_record_unchanged(record, snapshot)


@pytest.mark.parametrize(
    ("reader", "kind", "expect_none_gain"),
    [
        ("to_legacy_record", "physical", True),
        ("read_mutable_record", "physical", True),
        ("to_legacy_record", "digital", False),
    ],
)
@pytest.mark.parametrize("layout", ["uniform", "expanded"])
def test_flattened_diverging_gain_and_missing_channel_round_trip(
    tmp_path, reader, kind, expect_none_gain, layout
):
    """Diverging segment gains and absent channels round-trip without error."""
    path = "sample-data/multi-segment/s00001/s00001-2896-10-10-00-31"
    record = _read_flattened(
        path,
        reader=reader,
        kind=kind,
        layout=layout,
        start=2225802,
        stop=2225810,
    )
    assert None in record.fmt
    if expect_none_gain:
        assert record.adc_gain is None

    snapshot = _snapshot_record(record, kind=kind, layout=layout)
    local_dest = tmp_path / "out"
    archive_dest = tmp_path / "out.wfdb"

    _write_with("function", local_dest, record)
    assert_flattened_round_trip(local_dest, record, kind=kind, layout=layout)
    _assert_record_unchanged(record, snapshot)

    _write_with("method", archive_dest, record)
    assert_flattened_round_trip(archive_dest, record, kind=kind, layout=layout)
    _assert_record_unchanged(record, snapshot)


@pytest.mark.parametrize("reader", ["to_legacy_record", "read_mutable_record"])
@pytest.mark.parametrize("layout", ["uniform", "expanded"])
def test_flattened_diverging_segment_formats_sets_adc_res_32(tmp_path, reader, layout):
    """Diverging segment formats resolve to format 32 with adc_res 32."""
    source = tmp_path / "diverging"
    with wfdb.SegmentedRecordWriter(source, fs=100, layout="variable") as writer:
        writer.add(
            np.array([[0.1, 0.2], [0.3, 0.4]]),
            formats=["16", "16"],
            channel_names=["I", "II"],
            units=["mV", "mV"],
        )
        writer.add(
            np.array([[0.5, 0.6], [0.7, 0.8]]),
            formats=["16", "24"],
            channel_names=["I", "II"],
            units=["mV", "mV"],
        )

    record = _read_flattened(source, reader=reader, kind="physical", layout=layout)
    assert record.fmt is None
    assert record.adc_res is None
    snapshot = _snapshot_record(record, kind="physical", layout=layout)

    destination = tmp_path / "out"
    wfdb.write_record(destination, record)

    assert_flattened_round_trip(destination, record, kind="physical", layout=layout)
    _assert_record_unchanged(record, snapshot)


@pytest.mark.parametrize("reader", ["to_legacy_record", "read_mutable_record"])
@pytest.mark.parametrize("kind", ["physical", "digital"])
@pytest.mark.parametrize("layout", ["uniform", "expanded"])
def test_flattened_shared_file_distinct_formats_recodes_to_32(
    tmp_path, reader, kind, layout
):
    """Mixed formats sharing one file recode to format 32 and adc_res 32."""
    source = tmp_path / "shared_formats"
    with wfdb.SegmentedRecordWriter(source, fs=100, layout="variable") as writer:
        writer.add(
            np.array([[0.1, np.nan], [np.nan, 0.4], [0.3, 0.2]]),
            formats=["16", "212"],
            channel_names=["I", "II"],
            units=["mV", "mV"],
        )

    record = _read_flattened(source, reader=reader, kind=kind, layout=layout)
    assert record.fmt == ["16", "212"]
    assert record.file_name is None
    assert record.adc_res is None
    snapshot = _snapshot_record(record, kind=kind, layout=layout)

    destination = tmp_path / "out"
    wfdb.write_record(destination, record)

    assert_flattened_round_trip(destination, record, kind=kind, layout=layout)
    _assert_record_unchanged(record, snapshot)


def test_flattened_adc_res_and_sig_name_variations(tmp_path):
    """Explicit, partial, and omitted metadata fields stay consistent."""
    path = "sample-data/multi-segment/p000878/p000878-2137-10-26-16-57"

    explicit = _read_flattened(
        path,
        reader="to_legacy_record",
        kind="physical",
        layout="uniform",
        start=3700,
        stop=3800,
    )
    explicit.adc_res = [16] * 4
    explicit_dest = tmp_path / "explicit"
    wfdb.write_record(explicit_dest, explicit)
    explicit_header = wfdb.read_header(explicit_dest)
    assert wfdb.check_record(str(explicit_dest)) == []
    assert [s.format for s in explicit_header.signals] == ["32"] * 4
    assert [s.adc_res for s in explicit_header.signals] == [16] * 4
    assert explicit.adc_res == [16] * 4

    partial = _read_flattened(
        path,
        reader="to_legacy_record",
        kind="physical",
        layout="uniform",
        start=3700,
        stop=3800,
    )
    partial.adc_res = [8, None, None, None]
    partial_dest = tmp_path / "partial"
    wfdb.write_record(partial_dest, partial)
    partial_header = wfdb.read_header(partial_dest)
    assert wfdb.check_record(str(partial_dest)) == []
    assert [s.format for s in partial_header.signals] == ["32"] * 4
    assert [s.adc_res for s in partial_header.signals] == [8, 32, 32, 32]
    assert partial.adc_res == [8, None, None, None]

    unnamed = _read_flattened(
        path,
        reader="to_legacy_record",
        kind="physical",
        layout="uniform",
        start=3700,
        stop=3800,
    )
    unnamed.sig_name = None
    unnamed_dest = tmp_path / "unnamed"
    wfdb.write_record(unnamed_dest, unnamed)
    unnamed_header = wfdb.read_header(unnamed_dest)
    assert wfdb.check_record(str(unnamed_dest)) == []
    assert [s.format for s in unnamed_header.signals] == ["32"] * 4
    assert [s.adc_res for s in unnamed_header.signals] == [32] * 4
    assert [s.name for s in unnamed_header.signals] == [None] * 4
    assert unnamed.sig_name is None
    assert unnamed.adc_res is None


@pytest.mark.parametrize(
    ("path", "start", "stop"),
    [
        ("sample-data/multi-segment/p000878/p000878-2137-10-26-16-57", 3700, 3800),
        ("sample-data/multi-segment/s25047/s25047-2704-05-04-10-44", 25735, 25750),
    ],
)
@pytest.mark.parametrize("layout", ["uniform", "expanded"])
@pytest.mark.parametrize("kind", ["physical", "digital"])
def test_flattened_record_write_matches_recorddata_write(
    tmp_path, path, start, stop, layout, kind
):
    """Flattened Record writing matches RecordData.write values and masks."""
    data = wfdb.read_record(path, start=start, stop=stop, kind=kind, layout=layout)
    record = data.to_legacy_record()

    rd_dest = tmp_path / "recorddata"
    rec_dest = tmp_path / "record"
    if kind == "digital":
        data.write(rd_dest, formats="32")
    else:
        data.write(rd_dest)
    wfdb.write_record(rec_dest, record)

    assert wfdb.check_record(str(rd_dest)) == []
    assert wfdb.check_record(str(rec_dest)) == []

    from_rd = wfdb.read_record(rd_dest, kind=kind, layout=layout)
    from_rec = wfdb.read_record(rec_dest, kind=kind, layout=layout)

    assert from_rec.metadata.fs == from_rd.metadata.fs
    assert from_rec.metadata.n_frames == from_rd.metadata.n_frames
    assert from_rec.metadata.n_signals == from_rd.metadata.n_signals
    assert [s.name for s in from_rec.metadata.signals] == [
        s.name for s in from_rd.metadata.signals
    ]

    if layout == "uniform":
        assert from_rec.signals.values.shape == from_rd.signals.values.shape
        rec_channels = from_rec.signals.values.T
        rd_channels = from_rd.signals.values.T
    else:
        assert len(from_rec.signals.values) == len(from_rd.signals.values)
        for rec_ch, rd_ch in zip(from_rec.signals.values, from_rd.signals.values):
            assert rec_ch.shape == rd_ch.shape
        rec_channels = from_rec.signals.values
        rd_channels = from_rd.signals.values

    if kind == "physical":
        for rec_ch, rd_ch, rec_sig, rd_sig in zip(
            rec_channels,
            rd_channels,
            from_rec.metadata.signals,
            from_rd.metadata.signals,
        ):
            np.testing.assert_array_equal(np.isnan(rec_ch), np.isnan(rd_ch))
            valid = ~np.isnan(rd_ch)
            if np.any(valid):
                tol = 0.5 / rec_sig.adc_gain + 0.5 / rd_sig.adc_gain
                np.testing.assert_allclose(
                    rec_ch[valid], rd_ch[valid], atol=tol, rtol=0
                )
    else:
        for rec_ch, rd_ch in zip(rec_channels, rd_channels):
            rec_mask = np.ma.getmaskarray(rec_ch)
            rd_mask = np.ma.getmaskarray(rd_ch)
            np.testing.assert_array_equal(rec_mask, rd_mask)
            valid = ~rd_mask
            if np.any(valid):
                np.testing.assert_array_equal(rec_ch.data[valid], rd_ch.data[valid])
