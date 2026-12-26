"""Tests of the JSON encoding of header files."""

import datetime
import json
import shutil
import warnings
from pathlib import Path

import numpy as np
import pytest

import wfdb
from wfdb.io import _header
from wfdb.io._json_header import _json_header_text
from wfdb.io.header import HeaderSyntaxError, parse_header_content

SAMPLE_DATA = Path("sample-data")


def _sample_headers():
    return sorted(
        path for path in SAMPLE_DATA.rglob("*.hea") if "%" not in path.as_posix()
    )


def _comparable(parsed):
    """Return the parsed fields, with the two spellings of "not given" merged.

    The classic encoding writes a placeholder of 0 for some fields that are not
    given, which a JSON header leaves out.

    """
    record = dict(vars(parsed.record_fields))
    record["sig_len"] = record["sig_len"] or None
    if not hasattr(parsed, "signals"):
        return record, parsed.segments, parsed.comments
    signals = []
    for signal in parsed.signals or ():
        fields = dict(vars(signal))
        fields["adc_res"] = fields["adc_res"] or None
        if record["sig_len"] is None:
            fields["checksum"] = fields["checksum"] or None
        fields["sig_name"] = (fields["sig_name"] or "").strip() or None
        # JSON holds checksums as signed 16-bit integers
        if fields["checksum"] is not None:
            fields["checksum"] %= 65536
        signals.append(fields)
    return record, signals, parsed.comments


@pytest.mark.parametrize("path", _sample_headers(), ids=str)
def test_sample_header_reads_the_same_from_json(path):
    text = path.read_bytes().decode("utf-8", "replace")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            classic = _header._parse_header_fields(text)
    except HeaderSyntaxError:
        pytest.skip("not a valid classic header")
    lines, _ = parse_header_content(text)
    # The comments as the reader gives them, so both encodings hold the same
    lines += ["#" + comment for comment in classic.comments]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        converted = _json_header_text(lines)
    parsed = _header._parse_header_fields(converted)
    assert _comparable(parsed) == _comparable(classic)
    # Converting what was read gives the same JSON again
    assert _header._parse_header_fields(converted) == parsed


def _write(tmp_path, name, header):
    (tmp_path / f"{name}.hea").write_text(json.dumps(header), encoding="utf-8")
    return str(tmp_path / name)


def _minimal(**changes):
    header = {
        "wfdb_version": "2.0",
        "record_name": "rec",
        "files": [{"name": "rec.dat", "format": 16, "signals": [{}]}],
    }
    header.update(changes)
    return {key: value for key, value in header.items() if value is not ...}


@pytest.mark.parametrize("prefix", [b"", b"\xef\xbb\xbf", b" \r\n\t"])
def test_detection_skips_byte_order_mark_and_whitespace(tmp_path, prefix):
    content = prefix + json.dumps(_minimal()).encode()
    (tmp_path / "rec.hea").write_bytes(content)
    assert wfdb.rdheader(str(tmp_path / "rec")).file_name == ["rec.dat"]


def test_defaults_match_a_classic_header(tmp_path):
    (tmp_path / "classic.hea").write_text("rec 1\nrec.dat 16\n")
    record = _write(tmp_path, "rec", _minimal())
    assert wfdb.read_header(record) == wfdb.read_header(str(tmp_path / "classic"))


def test_a_field_given_without_the_ones_before_it(tmp_path):
    """A name or a base time can be given alone, unlike in a classic header."""
    header = _minimal(base_time="13:05:00.250")
    header["files"][0]["signals"][0]["name"] = "II"
    record = _write(tmp_path, "rec", header)
    (tmp_path / "classic.hea").write_text(
        "rec 1 250 0 13:05:00.25\nrec.dat 16 0 0 0 0 0 0 II\n"
    )
    assert wfdb.read_header(record) == wfdb.read_header(str(tmp_path / "classic"))
    # and it can be written back as a classic header
    read = wfdb.rdheader(record)
    out = tmp_path / "out"
    out.mkdir()
    read.wrheader(write_dir=str(out))
    written = wfdb.rdheader(str(out / "rec"))
    for field in ("record_name", "sig_len", "base_time", "sig_name", "file_name"):
        assert getattr(written, field) == getattr(read, field)


def test_unknown_checksum_is_not_read_as_zero(tmp_path):
    header = _minimal(number_of_frames=4)
    header["files"][0]["signals"][0]["name"] = "II"
    record = _write(tmp_path, "rec", header)
    assert wfdb.read_header(record).signals[0].checksum is None


@pytest.mark.parametrize(
    ("encoding", "checksums"), [("classic", [7, 0]), ("json", [7, None])]
)
def test_wrheader_with_an_unknown_checksum_before_a_name(tmp_path, encoding, checksums):
    header = _minimal(number_of_frames=4)
    header["files"][0]["signals"] = [{"name": "I", "checksum": 7}, {"name": "II"}]
    read = wfdb.rdheader(_write(tmp_path, "rec", header))
    out = tmp_path / "out"
    out.mkdir()
    read.wrheader(write_dir=str(out), header_encoding=encoding)
    written = wfdb.rdheader(str(out / "rec"))
    assert written.sig_name == ["I", "II"]
    assert written.checksum == checksums
    # The record itself is left as it was
    assert read.checksum == [7, None]


@pytest.mark.parametrize("encoding", ["classic", "json"])
@pytest.mark.parametrize("layout", ["uniform", "expanded"])
def test_wrheader_computes_an_unknown_checksum_from_the_samples(
    tmp_path, encoding, layout
):
    """With the samples at hand, an unknown checksum is computed, not 0."""
    header = _minimal(number_of_frames=4)
    header["files"][0]["signals"] = [{"name": "I", "checksum": 16}, {"name": "II"}]
    np.array([[1, 2], [3, 4], [5, 6], [7, 8]], dtype="<i2").tofile(tmp_path / "rec.dat")
    path = _write(tmp_path, "rec", header)
    read = wfdb.read_record(path, kind="digital", layout=layout).to_legacy_record()
    out = tmp_path / "out"
    out.mkdir()
    read.wrheader(
        write_dir=str(out), header_encoding=encoding, expanded=layout == "expanded"
    )
    written = wfdb.read_header(out / "rec")
    assert [signal.checksum for signal in written.signals] == [16, 2 + 4 + 6 + 8]
    assert read.checksum == [16, None]


def test_later_minor_version_ignores_unknown_keys(tmp_path):
    header = _minimal(wfdb_version="2.1", x_site="A")
    header["files"][0]["x_file"] = 1
    header["files"][0]["signals"][0]["x_signal"] = None
    assert wfdb.rdheader(_write(tmp_path, "rec", header)).n_sig == 1


def _signal_change(**fields):
    header = _minimal()
    header["files"][0]["signals"][0].update(fields)
    return header


def _file_change(**fields):
    header = _minimal()
    header["files"][0].update(fields)
    return header


@pytest.mark.parametrize(
    "header, message",
    [
        (_minimal(wfdb_version=...), "wfdb_version"),
        (_minimal(wfdb_version="1.0"), "unsupported 'wfdb_version'"),
        (_minimal(wfdb_version="3.0"), "unsupported 'wfdb_version'"),
        (_minimal(wfdb_version=2.0), "wfdb_version"),
        (_minimal(x_site="A"), "unknown key 'x_site'"),
        (_minimal(base_time=None), "must not be null"),
        (_minimal(record_name="a.b"), "record_name"),
        (_minimal(record_name=...), "no 'record_name'"),
        (_minimal(sampling_frequency=0), "greater than zero"),
        (_minimal(sampling_frequency="250"), "must be a number"),
        (_minimal(sampling_frequency=True), "must be a number"),
        (_minimal(number_of_frames=1.5), "must be an integer"),
        (_minimal(base_time="13:05"), "base_time"),
        (_minimal(base_time="25:00:00"), "base_time"),
        (_minimal(base_date="1989-04-25"), "without 'base_time'"),
        (_minimal(base_time="13:05:00", base_date="25/4/1989"), "base_date"),
        (_minimal(base_time="13:05:00", base_date="1989-02-30"), "base_date"),
        (_minimal(comments=["a\nb"]), "comments"),
        (_minimal(segments=[{"length": 1}], number_of_signals=1), "segments"),
        (_minimal(number_of_signals=1), "without 'segments'"),
        (_minimal(files=..., segments=[{"length": 1}], number_of_signals=1), "needs"),
        (_minimal(files=..., segments=[], number_of_signals=1), "empty"),
        (_file_change(name="../rec.dat"), "name"),
        (_file_change(name="a b.dat"), "name"),
        (_file_change(name="http:x"), "name"),
        (_file_change(format=0), "must not have a 'name'"),
        (_file_change(signals=[]), "empty"),
        (_signal_change(adc_gain=0), "adc_gain"),
        (_signal_change(adc_resolution=0), "adc_resolution"),
        (_signal_change(units="m V"), "units"),
        (_signal_change(name=" II"), "name"),
        (_signal_change(name=""), "name"),
        (_signal_change(checksum=32768), "checksum"),
        (_signal_change(description="II"), "unknown key"),
    ],
)
def test_invalid_headers_are_refused(tmp_path, header, message):
    record = _write(tmp_path, "rec", header)
    with pytest.raises(HeaderSyntaxError, match=message):
        wfdb.rdheader(record)


@pytest.mark.parametrize(
    "content, message",
    [
        (b'{"wfdb_version": "2.0",}', "invalid JSON header"),
        (b'{"wfdb_version": "2.0", "wfdb_version": "2.0"}', "repeated"),
        (b'{"sampling_frequency": NaN}', "not a JSON number"),
        (b'{"record_name": "\xff"}', "not UTF-8"),
        (b"{" * 100000, "invalid JSON header"),
    ],
)
def test_malformed_json_is_refused(tmp_path, content, message):
    (tmp_path / "rec.hea").write_bytes(content)
    with pytest.raises(HeaderSyntaxError, match=message):
        wfdb.rdheader(str(tmp_path / "rec"))


def _signals(record):
    return wfdb.rdrecord(record, physical=False, smooth_frames=False).e_d_signal


def _assert_same_signals(first, second):
    for a, b in zip(_signals(first), _signals(second), strict=True):
        np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("record", ["100", "a103l", "test01_00s", "100_3chan"])
def test_write_record_round_trip(tmp_path, record):
    source = wfdb.rdrecord(str(SAMPLE_DATA / record), physical=False, sampto=500)
    for encoding in ("classic", "json"):
        (tmp_path / encoding).mkdir()
        wfdb.write_record(tmp_path / encoding / "out", source, header_encoding=encoding)
    classic, converted = (str(tmp_path / e / "out") for e in ("classic", "json"))
    assert (tmp_path / "json" / "out.hea").read_bytes().startswith(b"{")
    assert not (tmp_path / "classic" / "out.hea").read_bytes().startswith(b"{")
    assert wfdb.read_header(converted) == wfdb.read_header(classic)
    _assert_same_signals(converted, classic)


def test_wrsamp_writes_the_documented_json(tmp_path):
    wfdb.wrsamp(
        "rec",
        fs=360,
        units=["mV"],
        sig_name=["II"],
        d_signal=np.array([[1], [2], [3]]),
        fmt=["16"],
        adc_gain=[200.0],
        baseline=[0],
        comments=[" indented", "Age: 58"],
        base_time=datetime.time(13, 5, 0, 250000),
        base_date=datetime.date(1989, 4, 25),
        write_dir=str(tmp_path),
        header_encoding="json",
    )
    assert json.loads((tmp_path / "rec.hea").read_text()) == {
        "wfdb_version": "2.0",
        "record_name": "rec",
        "sampling_frequency": 360,
        "number_of_frames": 3,
        "base_time": "13:05:00.25",
        "base_date": "1989-04-25",
        "files": [
            {
                "name": "rec.dat",
                "format": 16,
                "block_size": 0,
                "signals": [
                    {
                        "name": "II",
                        "adc_gain": 200,
                        "baseline": 0,
                        "units": "mV",
                        "adc_resolution": 16,
                        "adc_zero": 0,
                        "initial_value": 1,
                        "checksum": 6,
                    }
                ],
            }
        ],
        "comments": [" indented", "Age: 58"],
    }
    assert wfdb.rdheader(str(tmp_path / "rec")).comments == [" indented", "Age: 58"]


def test_write_signals_to_an_archive(tmp_path):
    path = tmp_path / "rec.wfdb"
    wfdb.write_signals(
        path,
        np.zeros((10, 2)),
        fs=100,
        kind="physical",
        formats="16",
        channel_names=["I", "II"],
        units=["mV", "mV"],
        header_encoding="json",
    )
    assert wfdb.read_header(path).n_frames == 10
    assert wfdb.rdrecord(str(path)).p_signal.shape == (10, 2)


@pytest.mark.parametrize("layout", ["variable", "fixed"])
@pytest.mark.parametrize("suffix", ["", ".wfdb"])
def test_segmented_record_round_trip(tmp_path, layout, suffix):
    records = {}
    start = datetime.datetime(2020, 1, 1, 12)
    for encoding in ("classic", "json"):
        (tmp_path / encoding).mkdir()
        path = str(tmp_path / encoding / "rec") + suffix
        # A fixed layout record with a gap cannot be read by rdrecord
        offsets = (0, 20) if layout == "variable" else (0, 5)
        with wfdb.SegmentedRecordWriter(
            path, fs=100, formats="16", layout=layout, header_encoding=encoding
        ) as writer:
            for offset in offsets:
                writer.add(
                    np.full((500, 1), 0.5),
                    start=start + datetime.timedelta(seconds=offset),
                    channel_names=["II"],
                    units=["mV"],
                )
        records[encoding] = path
    first, second = records["classic"], records["json"]
    assert wfdb.read_header(first) == wfdb.read_header(second)
    a = wfdb.rdrecord(first)
    b = wfdb.rdrecord(second)
    np.testing.assert_array_equal(a.p_signal, b.p_signal)
    assert wfdb.check_record(second) == []

    # Selected segments can be written again in either encoding
    data = wfdb.read_segments(second, layout="uniform")
    (tmp_path / "again").mkdir()
    again = str(tmp_path / "again" / "rec") + suffix
    data.write(again, header_encoding="json")
    np.testing.assert_array_equal(wfdb.rdrecord(again).p_signal, b.p_signal)


@pytest.mark.parametrize(
    "record",
    ["multi-segment/fixed1/v102s", "multi-segment/s25047/s25047-2704-05-04-10-44"],
)
def test_multi_record_wrsamp(tmp_path, record):
    path = SAMPLE_DATA / record
    source = wfdb.rdrecord(str(path), m2s=False, physical=False)
    source.wrsamp(write_dir=str(tmp_path), header_encoding="json")
    out = str(tmp_path / source.record_name)
    assert Path(out + ".hea").read_bytes().startswith(b"{")
    assert wfdb.read_header(out) == wfdb.read_header(str(path))
    np.testing.assert_array_equal(
        wfdb.rdrecord(out).p_signal, wfdb.rdrecord(str(path)).p_signal
    )


def test_segments_can_mix_encodings(tmp_path):
    for name in ("v102s", "v102s_layout", "v102s_1", "v102s_2", "v102s_3"):
        for source in (SAMPLE_DATA / "multi-segment" / "fixed1").glob(f"{name}*"):
            shutil.copy(source, tmp_path)
    main = tmp_path / "v102s.hea"
    lines, comments = parse_header_content(main.read_text())
    main.write_text(_json_header_text(lines + comments))
    expected = wfdb.rdrecord(str(SAMPLE_DATA / "multi-segment/fixed1/v102s"))
    np.testing.assert_array_equal(
        wfdb.rdrecord(str(tmp_path / "v102s")).p_signal, expected.p_signal
    )


@pytest.mark.parametrize("encoding", ["JSON", "yaml", None])
def test_unknown_header_encoding_writes_nothing(tmp_path, encoding):
    source = wfdb.rdrecord(str(SAMPLE_DATA / "100"), physical=False, sampto=10)
    with pytest.raises(ValueError, match="header_encoding"):
        wfdb.write_record(tmp_path / "out", source, header_encoding=encoding)
    assert list(tmp_path.iterdir()) == []
