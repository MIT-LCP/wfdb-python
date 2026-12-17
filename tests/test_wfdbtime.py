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
