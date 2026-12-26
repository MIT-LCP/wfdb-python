"""Compare writer output with fixed bytes generated from wfdb 5.17.0."""

import copy
import sys
import tempfile
import zipfile
from datetime import date, time
from functools import partial
from pathlib import Path

import numpy as np
import pytest

import wfdb
from tests._legacy_reader import read_mutable_record

FIXTURE_ROOT = Path(__file__).parent / "fixtures" / "writer_bytes"


def _masked_mixed_formats(path):
    values = np.ma.array(
        [[1, 2], [0, 0], [3, 4]],
        mask=[[False, False], [True, True], [False, False]],
        dtype=np.int16,
    )
    wfdb.write_signals(
        path,
        values,
        fs=125,
        kind="digital",
        formats=["16", "212"],
        channel_names=["I", "II"],
        units=["mV", "mV"],
        adc_gain=[200.0, 200.0],
        baseline=[0, 0],
    )


def _expanded_mixed_spf(path):
    values = (
        np.ma.array([1, 2, 3, 4], mask=[0, 1, 0, 0], dtype=np.int16),
        np.ma.array([-1, -2], mask=[0, 1], dtype=np.int16),
    )
    wfdb.write_signals(
        path,
        values,
        fs=125,
        kind="digital",
        formats=["16", "212"],
        channel_names=["I", "II"],
        units=["mV", "mV"],
        samples_per_frame=[2, 1],
        adc_gain=[200.0, 200.0],
        baseline=[0, 0],
    )


def _calculated_calibration(path):
    values = np.array([[0.1, 0.2], [np.nan, -0.3], [0.4, 0.5]])
    wfdb.write_signals(
        path,
        values,
        fs=125,
        kind="physical",
        formats=["16", "24"],
        channel_names=["I", "II"],
        units=["mV", "mV"],
    )


def _record_inferred_format(path):
    record = wfdb.Record(
        record_name="source",
        n_sig=1,
        fs=125,
        sig_len=4,
        sig_name=["I"],
        units=["mV"],
        p_signal=np.array([[0.0], [0.125], [np.nan], [-0.25]]),
    )
    wfdb.write_record(path, record)


def _record_line_details(path):
    record = wfdb.Record(
        record_name="source",
        n_sig=1,
        fs=128.5,
        counter_freq=250.25,
        base_counter=12,
        sig_len=3,
        base_time=time(8, 26, 4, 120000),
        base_date=date(2020, 2, 3),
        comments=["record comment"],
        sig_name=["I"],
        units=["mV"],
        fmt=["16"],
        adc_gain=[200.0],
        baseline=[0],
        d_signal=np.array([[1], [2], [3]], dtype=np.int16),
    )
    wfdb.write_record(path, record)


def _remaining_format(path, fmt, expanded):
    uniform = np.array([[1], [-2], [3], [4]], dtype=np.int16)
    values = [uniform[:, 0].repeat(2)] if expanded else uniform
    wfdb.write_signals(
        path,
        values,
        fs=125,
        kind="digital",
        formats=fmt,
        channel_names=["I"],
        units=["mV"],
        samples_per_frame=[2] if expanded else None,
        adc_gain=[200.0],
        baseline=[0],
        missing="none",
    )


def _declared_checksum(path, expanded, declaration):
    uniform = np.array([[1, -2], [3, 4], [-5, 6]], dtype=np.int16)
    record = wfdb.Record(
        record_name="copy",
        n_sig=2,
        fs=125,
        sig_len=3,
        sig_name=["I", "II"],
        units=["mV", "mV"],
        fmt=["16", "16"],
        adc_gain=[200.0, 200.0],
        baseline=[0, 0],
        samps_per_frame=[1, 1],
        e_d_signal=[uniform[:, 0].copy(), uniform[:, 1].copy()] if expanded else None,
        d_signal=None if expanded else uniform.copy(),
    )
    record.set_d_features(expanded=expanded)
    calculated = record.checksum
    record.checksum = {
        "omitted": None,
        "partial": [None, calculated[1]],
        "equivalent": [calculated[0] + 65536, calculated[1] - 65536],
        "stale": [calculated[0] + 1, calculated[1] - 1],
    }[declaration]
    record.set_defaults()
    record.wrsamp(expanded=expanded, write_dir=str(path.parent))


def _raw_skew(path):
    record = wfdb.Record(
        record_name="source",
        n_sig=2,
        fs=125,
        sig_len=4,
        sig_name=["I", "II"],
        units=["mV", "mV"],
        fmt=["16", "16"],
        adc_gain=[200.0, 200.0],
        baseline=[0, 0],
        skew=[0, 1],
        d_signal=np.array([[1, 10], [2, 20], [3, 30], [4, 40]], dtype=np.int16),
    )
    wfdb.write_record(path, record, signal_alignment="raw")


def _aligned_skew(path):
    read = wfdb.read_record(
        "sample-data/100skew",
        kind="physical",
        layout="uniform",
        stop=20,
        channels=[1, 0],
    )
    read.write(path, signal_alignment="aligned")


def _flattened_multisegment(path):
    record = read_mutable_record(
        "sample-data/multi-segment/041s/041s",
        kind="digital",
        layout="uniform",
        stop=8,
    )
    wfdb.write_record(path, record, signal_alignment="aligned")


def _variable_master(path):
    source = wfdb.rdheader("sample-data/multi-segment/p000878/p000878-2137-10-26-16-57")
    master = copy.copy(source)
    master.record_name = path.name
    master.wrheader(write_dir=str(path.parent))


def _archive(path):
    read = wfdb.read_record("sample-data/100", kind="digital", layout="uniform", stop=5)
    read.write(path.with_suffix(".wfdb"))


def _legacy_physical_calibration(path):
    record = wfdb.Record(
        record_name=path.name,
        n_sig=2,
        fs=125,
        sig_len=4,
        sig_name=["I", "II"],
        units=["mV", "mV"],
        fmt=["16", "16"],
        p_signal=np.array([[0.0, 0.2], [0.1, -0.3], [np.nan, 0.0], [0.4, 0.5]]),
    )
    record.set_d_features(do_adc=True)
    record.set_defaults()
    record.wrsamp(write_dir=str(path.parent))


def _legacy_expanded_digital(path):
    record = wfdb.Record(
        record_name=path.name,
        n_sig=2,
        fs=125,
        sig_len=3,
        sig_name=["I", "II"],
        units=["mV", "mV"],
        fmt=["16", "212"],
        adc_gain=[200.0, 100.0],
        baseline=[0, 0],
        samps_per_frame=[2, 1],
        e_d_signal=[
            np.array([1, 2, 3, 4, 5, 6], dtype=np.int16),
            np.array([-1, -2, -3], dtype=np.int16),
        ],
    )
    record.set_d_features(expanded=True)
    record.set_defaults()
    record.wrsamp(expanded=True, write_dir=str(path.parent))


def _legacy_byte_offset(path):
    record = wfdb.Record(
        record_name=path.name,
        n_sig=1,
        fs=125,
        sig_len=3,
        sig_name=["I"],
        units=["mV"],
        fmt=["16"],
        adc_gain=[200.0],
        baseline=[0],
        d_signal=np.array([[1], [2], [3]], dtype=np.int16),
    )
    record.set_d_features()
    record.byte_offset = [3]
    record.set_defaults()
    record.wrsamp(write_dir=str(path.parent))


def _legacy_fixed_master(path):
    segments = []
    for index in range(2):
        segment = wfdb.Record(
            record_name=f"part{index}",
            n_sig=1,
            fs=100,
            sig_len=3,
            sig_name=["I"],
            units=["mV"],
            fmt=["16"],
            adc_gain=[200.0],
            baseline=[0],
            d_signal=np.array([[index], [index + 1], [index + 2]]),
        )
        segment.set_d_features()
        segment.set_defaults()
        segments.append(segment)
    multi = wfdb.MultiRecord(
        record_name=path.name,
        n_sig=1,
        fs=100,
        sig_len=6,
        seg_name=[segment.record_name for segment in segments],
        seg_len=[3, 3],
        segments=segments,
        layout="fixed",
    )
    multi.wrsamp(write_dir=str(path.parent))


CASES = {
    "masked_mixed_formats": _masked_mixed_formats,
    "expanded_mixed_spf": _expanded_mixed_spf,
    "calculated_calibration": _calculated_calibration,
    "record_inferred_format": _record_inferred_format,
    "record_line_details": _record_line_details,
    "raw_skew": _raw_skew,
    "aligned_skew": _aligned_skew,
    "flattened_multisegment": _flattened_multisegment,
    "variable_master": _variable_master,
    "archive": _archive,
    "legacy_physical_calibration": _legacy_physical_calibration,
    "legacy_expanded_digital": _legacy_expanded_digital,
    "legacy_byte_offset": _legacy_byte_offset,
    "legacy_fixed_master": _legacy_fixed_master,
}

for _fmt in ("32", "508", "516", "524"):
    for _expanded in (False, True):
        CASES[f"format_{_fmt}_{'expanded' if _expanded else 'uniform'}"] = partial(
            _remaining_format, fmt=_fmt, expanded=_expanded
        )
for _expanded in (False, True):
    for _declaration in ("equivalent", "stale"):
        CASES[f"checksum_{_declaration}_{'expanded' if _expanded else 'uniform'}"] = (
            partial(_declared_checksum, expanded=_expanded, declaration=_declaration)
        )


def _written_bytes(path, *, archive):
    """Capture complete files, or the members of a ZIP archive."""
    if archive:
        with zipfile.ZipFile(path.with_suffix(".wfdb")) as source:
            return {name: source.read(name) for name in source.namelist()}
    return {
        file.name: file.read_bytes() for file in path.parent.iterdir() if file.is_file()
    }


def _with_6_0_header_changes(name, content):
    """Apply the intended header changes since 5.17.0 to a fixture.

    Checksums are now written as signed 16-bit integers, and comments
    directly after the "#", as the WFDB specification gives them. A comment
    read from a header keeps its space, so only one given to the writer
    changes.
    """
    if not name.endswith(".hea"):
        return content
    lines = content.decode().split("\n")
    record = lines[0].split()
    n_sig = 0 if "/" in record[0] else int(record[1]) if len(record) > 1 else 0
    signal = 0
    for i, line in enumerate(lines[1:], start=1):
        if line == "# record comment":
            lines[i] = "#" + line[2:]
        elif line and signal < n_sig:
            fields = line.split(" ")
            if len(fields) > 6:
                fields[6] = str((int(fields[6]) + 32768) % 65536 - 32768)
            lines[i] = " ".join(fields)
            signal += 1
    return "\n".join(lines).encode()


@pytest.mark.parametrize("case", CASES)
def test_writer_output_matches_5_17_0_bytes(tmp_path, case):
    """Each selected write retains its 5.17.0 header and signal bytes."""
    output = tmp_path / "output"
    output.mkdir()
    path = output / "copy"
    CASES[case](path)
    actual = _written_bytes(path, archive=case == "archive")
    expected_dir = FIXTURE_ROOT / case
    expected = {
        file.name: _with_6_0_header_changes(file.name, file.read_bytes())
        for file in expected_dir.iterdir()
    }
    assert actual.keys() == expected.keys()
    for name in expected:
        assert actual[name] == expected[name], f"{case}: {name} differs from 5.17.0"


@pytest.mark.parametrize("expanded", [False, True], ids=["uniform", "expanded"])
@pytest.mark.parametrize(
    ("declaration", "error_type", "message"),
    [
        ("omitted", Exception, "Missing field required: checksum"),
        (
            "partial",
            TypeError,
            "('Channel 0 of field `checksum` must be one of the following "
            "types:', (<class 'int'>, <class 'numpy.integer'>))",
        ),
    ],
)
def test_invalid_checksum_declarations_leave_no_files(
    tmp_path, expanded, declaration, error_type, message
):
    """The 5.17.0 checksum errors occur before a file is created."""
    # These awkward error types and messages pin 5.17.0 behavior. If a later
    # writer deliberately improves them, update this test and the changelog.
    with pytest.raises(error_type) as error:
        _declared_checksum(tmp_path / "copy", expanded, declaration)
    assert str(error.value) == message
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    ("source", "field", "value", "message"),
    [
        (
            "sample-data/100",
            "record_name",
            "bad name",
            "record_name must be 1 to 50 ASCII letters, digits, underscores or "
            "hyphens, and must not start with a hyphen",
        ),
        ("sample-data/100", "fs", -1, "fs must be a positive number"),
        (
            "sample-data/100",
            "sig_len",
            -1,
            "sig_len must be a non-negative integer",
        ),
        (
            "sample-data/100",
            "fmt",
            ["invalid", "212"],
            "('File formats must be valid WFDB dat formats:', "
            "['8', '16', '32', '61', '80', '160', '212', '310', '311', "
            "'24', '508', '516', '524'])",
        ),
        (
            "sample-data/100",
            "sig_name",
            [" I", "II"],
            "sig_name strings may not begin or end with whitespace.",
        ),
        (
            "sample-data/multi-segment/041s/041s",
            "record_name",
            "bad name",
            "record_name must be 1 to 50 ASCII letters, digits, underscores or "
            "hyphens, and must not start with a hyphen",
        ),
        (
            "sample-data/multi-segment/041s/041s",
            "fs",
            -1,
            "fs must be a positive number",
        ),
        (
            "sample-data/multi-segment/041s/041s",
            "n_seg",
            -1,
            "n_seg must be a positive integer",
        ),
        (
            "sample-data/multi-segment/041s/041s",
            "seg_len",
            [1],
            "The length of field: seg_len does not match field n_seg.",
        ),
        (
            "sample-data/multi-segment/041s/041s",
            "seg_name",
            ["041s01"],
            "The length of field: seg_name does not match field n_seg.",
        ),
        (
            "sample-data/multi-segment/041s/041s",
            "seg_name",
            ["041s01", "bad name"],
            "Non-null segment names must be 1 to 50 ASCII letters, digits, "
            "underscores or hyphens, and must not start with a hyphen. Null "
            "segment names must be set to '~'",
        ),
    ],
)
def test_invalid_header_errors_match_5_17_0(tmp_path, source, field, value, message):
    """Invalid header fields retain their 5.17.0 error and leave no files."""
    record = wfdb.rdheader(source)
    record.record_name = "copy"
    setattr(record, field, value)
    with pytest.raises(ValueError) as error:
        record.wrheader(write_dir=str(tmp_path))
    assert str(error.value) == message
    assert list(tmp_path.iterdir()) == []


def _generate_fixtures(cases):
    """Write fixtures once from the 5.17.0 release tree."""
    for case in cases:
        write = CASES[case]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "copy"
            write(path)
            files = _written_bytes(path, archive=case == "archive")
        fixture_dir = FIXTURE_ROOT / case
        if fixture_dir.exists():
            raise FileExistsError(f"fixture already exists: {fixture_dir}")
        fixture_dir.mkdir(parents=True)
        for name, content in files.items():
            (fixture_dir / name).write_bytes(content)


if __name__ == "__main__":
    if sys.argv[1:] == ["--generate"]:
        selected = CASES
    elif len(sys.argv) == 3 and sys.argv[1] == "--generate":
        selected = [sys.argv[2]]
    else:
        raise SystemExit(
            "usage: python tests/test_writer_byte_fixtures.py --generate [case]"
        )
    _generate_fixtures(selected)
