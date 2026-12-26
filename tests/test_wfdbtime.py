"""Time conversions of the wfdbtime function."""

import wfdb


def _wfdbtime_lines(record_name, input_times, capsys):
    wfdb.wfdbtime(record_name, input_times)
    return [line.split() for line in capsys.readouterr().out.splitlines()]


def test_wfdbtime_times_of_an_hour_or_more(capsys):
    """Times of an hour or more are split into hours, minutes and seconds."""
    lines = _wfdbtime_lines("sample-data/drive02", ["s78000", "3600", "e"], capsys)
    assert lines == [
        ["s78000", "01:23:52.258", "01:23:52.258"],
        ["s55800", "01:00:00.000", "01:00:00.000"],
        ["s78056", "01:23:55.871", "01:23:55.871"],
    ]


def test_wfdbtime_absolute_times(tmp_path, capsys):
    """Absolute times give the elapsed time and do not stop later arguments."""
    (tmp_path / "long.hea").write_text(
        "long 1 250 1350000 10:00:00 01/02/2020\nlong.dat 16 200 16 0 0 0 0 ECG\n"
    )
    lines = _wfdbtime_lines(
        str(tmp_path / "long"),
        ["11:20:00.000 01/02/2020", "s250", "e"],
        capsys,
    )
    assert lines == [
        ["s1200000", "01:20:00.000", "[11:20:00.000000", "01/02/2020]"],
        ["s250", "00:00:01.000", "[10:00:01.000000", "01/02/2020]"],
        ["s1350000", "01:30:00.000", "[11:30:00.000000", "01/02/2020]"],
    ]


def test_wfdbtime_rounds_to_nearest_sample(capsys):
    """Elapsed times are rounded to the nearest sample, not truncated."""
    # 0.175 * 360 == 62.99999999999999 in floating point, and 0.694 is the
    # time printed for sample 250
    times = ["0.175", "s250", "0.694", "0:01:00.694", "1:00:00.694"]
    lines = _wfdbtime_lines("sample-data/100", times, capsys)
    assert [line[:2] for line in lines] == [
        ["s63", "00:00:00.175"],
        ["s250", "00:00:00.694"],
        ["s250", "00:00:00.694"],
        ["s21850", "00:01:00.694"],
        ["s1296250", "01:00:00.694"],
    ]


def test_wfdbtime_rounds_absolute_times(tmp_path, capsys):
    """Absolute times are rounded to the nearest sample, not truncated."""
    (tmp_path / "rec.hea").write_text(
        "rec 1 360 3600 10:00:00 01/02/2020\nrec.dat 16 200 16 0 0 0 0 ECG\n"
    )
    times = ["10:00:00.175 01/02/2020", "10:00:00.694 01/02/2020"]
    lines = _wfdbtime_lines(str(tmp_path / "rec"), times, capsys)
    assert [line[0] for line in lines] == ["s63", "s250"]


def test_wfdbtime_before_record_start(tmp_path, capsys):
    """An absolute time before the record starts gives a negative sample."""
    (tmp_path / "rec.hea").write_text(
        "rec 1 360 3600 10:00:00 01/02/2020\nrec.dat 16 200 16 0 0 0 0 ECG\n"
    )
    lines = _wfdbtime_lines(str(tmp_path / "rec"), ["09:59:59.000 01/02/2020"], capsys)
    assert lines[0][0] == "s-360"
