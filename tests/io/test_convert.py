import datetime
import math
import os
import shutil
import struct
import tracemalloc
import wave
from pathlib import Path

import numpy as np
import pytest
from scipy.io import loadmat

import wfdb
from wfdb.io.annotation import rdann
from wfdb.io.convert import read_wav, wfdb_to_wav
from wfdb.io.convert.csv import csv2ann, csv_to_wfdb
from wfdb.io.convert.edf import rdedfann, read_edf, wfdb_to_edf
from wfdb.io.convert.matlab import wfdb_to_mat
from wfdb.io.record import Record, rdheader, rdrecord, wrsamp
from wfdb.plot import plot_wfdb


def assert_edf_header_calibration(record, edf_path):
    """Compare converted frames with independent EDF header scaling."""
    with Path(edf_path).open("rb") as edf_file:
        fixed_header = edf_file.read(256)
        n_sig = int(fixed_header[252:256])
        header_bytes = int(fixed_header[184:192])
        num_blocks = int(fixed_header[236:244])
        block_duration = float(fixed_header[244:252])
        signal_header = edf_file.read(256 * n_sig)
        offset = 0

        def fields(width):
            nonlocal offset
            raw = signal_header[offset : offset + width * n_sig]
            offset += width * n_sig
            return [
                raw[i * width : (i + 1) * width].decode().strip() for i in range(n_sig)
            ]

        labels = fields(16)
        fields(80)  # Transducer
        fields(8)  # Units
        physical_min = np.array(fields(8), dtype=float)
        physical_max = np.array(fields(8), dtype=float)
        digital_min = np.array(fields(8), dtype=float)
        digital_max = np.array(fields(8), dtype=float)
        fields(80)  # Prefilter
        samples_per_block = np.array(fields(8), dtype=int)
        frames_per_block = math.gcd(*samples_per_block)
        samples_per_frame = samples_per_block // frames_per_block
        physical_lsb = np.abs(
            (physical_max - physical_min) / (digital_max - digital_min)
        )

        assert record.sig_name == labels
        assert record.n_sig == n_sig
        assert record.fs == frames_per_block / block_duration
        assert record.samps_per_frame == samples_per_frame.tolist()
        assert record.sig_len == num_blocks * frames_per_block

        block_bytes = 2 * sum(samples_per_block)
        for block_index in {0, num_blocks // 2, num_blocks - 1}:
            edf_file.seek(header_bytes + block_index * block_bytes)
            block = np.frombuffer(edf_file.read(block_bytes), dtype="<i2")
            start = 0
            for channel, count in enumerate(samples_per_block):
                digital = block[start : start + count].astype(float)
                mean_digital = digital.reshape(frames_per_block, -1).mean(axis=1)
                expected = physical_min[channel] + (
                    (mean_digital - digital_min[channel])
                    * (physical_max[channel] - physical_min[channel])
                    / (digital_max[channel] - digital_min[channel])
                )
                first = block_index * frames_per_block
                actual = record.p_signal[first : first + frames_per_block, channel]
                np.testing.assert_allclose(
                    actual, expected, rtol=0, atol=physical_lsb[channel] / 4
                )
                start += count

    return physical_lsb


def assert_shared_record_metadata(mit, edf):
    """Compare record fields that should survive the EDF conversion."""
    fields = (
        "record_name",
        "n_sig",
        "fs",
        "samps_per_frame",
        "sig_len",
        "base_time",
        "base_date",
        "sig_name",
        "units",
        "file_name",
    )
    for field in fields:
        assert getattr(mit, field) == getattr(edf, field), field


class TestEdfToWfdb:
    """Tests for the io.convert.edf module."""

    def test_rdedfann(self):
        """Read EDF+ annotations without passing obsolete read_edf options."""
        info = rdedfann("sample-data/test_edfann.edf")
        assert info["comment"][:2] == ["Sleep stage W", "Sleep stage W"]
        assert all(sample is None for sample in info["sample_num"])

    def test_rdedfann_parses_signed_tals_and_multiple_annotations(self, tmp_path):
        """TAL byte delimiters separate events without splitting annotation text."""
        record_fields = [
            ("0", 8),
            ("", 80),
            ("", 80),
            ("01.01.00", 8),
            ("00.00.00", 8),
            ("512", 8),
            ("EDF+C", 44),
            ("1", 8),
            ("1", 8),
            ("1", 4),
        ]
        signal_fields = [
            ("EDF Annotations", 16),
            ("", 80),
            ("", 8),
            ("-1", 8),
            ("1", 8),
            ("-32768", 8),
            ("32767", 8),
            ("", 80),
            ("128", 8),
            ("", 32),
        ]
        header = "".join(value.ljust(width) for value, width in record_fields)
        header += "".join(value.ljust(width) for value, width in signal_fields)
        tal_bytes = (
            b"+0\x14\x14\x00"
            b"-0.25\x14Pre+event\x14Other event\x14\x00"
            b"+0.5\x15.2\x14Duration+event\x14\x00"
            b"+0.75\x14No duration\x14\x00"
        )
        edf_file = tmp_path / "signed_tals.edf"
        edf_file.write_bytes(header.encode() + tal_bytes.ljust(256, b"\x00"))

        info = rdedfann(str(edf_file))
        assert info["onset_time"] == [
            "-00:00:00.250",
            "-00:00:00.250",
            "00:00:00.500",
            "00:00:00.750",
        ]
        assert info["comment"] == [
            "Pre+event",
            "Other event",
            "Duration+event",
            "No duration",
        ]
        assert info["duration"] == [0.0, 0.0, 0.2, 0.0]

    @pytest.mark.parametrize("onset, expected_sample", [(1.3, 42), (1.265625, 40)])
    def test_rdedfann_sample_num_uses_fs(self, tmp_path, onset, expected_sample):
        """Both return modes round onset seconds to the nearest sample."""
        record_fields = [
            ("0", 8),
            ("", 80),
            ("", 80),
            ("01.01.00", 8),
            ("00.00.00", 8),
            ("768", 8),
            ("EDF+C", 44),
            ("2", 8),
            ("1", 8),
            ("2", 4),
        ]
        signal_fields = [
            (["ECG", "EDF Annotations"], 16),
            (["", ""], 80),
            (["mV", ""], 8),
            (["-32767", "-1"], 8),
            (["32767", "1"], 8),
            (["-32767", "-32768"], 8),
            (["32767", "32767"], 8),
            (["", ""], 80),
            (["32", "32"], 8),
            (["", ""], 32),
        ]
        header = "".join(value.ljust(width) for value, width in record_fields)
        for values, width in signal_fields:
            header += "".join(value.ljust(width) for value in values)
        ecg_block = np.zeros(32, dtype="<i2").tobytes()
        first_block = ecg_block + b"+0\x14\x14\x00".ljust(64, b"\x00")
        second_block = ecg_block + (
            b"+1\x14\x14\x00" + f"+{onset}\x15.5\x14Event\x14\x00".encode()
        ).ljust(64, b"\x00")
        edf_file = tmp_path / "onset.edf"
        edf_file.write_bytes(header.encode() + first_block + second_block)

        metadata = read_edf(str(edf_file), header_only=True, rdedfann_flag=True)
        assert metadata["fs"] == 32
        assert metadata["sig_len"] == 64
        info = rdedfann(str(edf_file))
        assert info["sample_num"] == [expected_sample]
        assert info["comment"] == ["Event"]
        annotation = rdedfann(str(edf_file), info_only=False, record_only=True)
        assert annotation.sample[0] == expected_sample

    @pytest.mark.parametrize("has_signal", [True, False])
    @pytest.mark.parametrize(
        "first_tal, comments, onset_times, samples, microsecond",
        [
            (b"+0.25\x14\x14\x00", ["Beat"], ["00:00:01.250"], [40], 250000),
            (
                b"+0.25\x14\x14Start\x14\x00",
                ["Start", "Beat"],
                ["00:00:00.000", "00:00:01.250"],
                [0, 40],
                250000,
            ),
            # Without a time-keeping annotation, the start is unknown
            (
                b"+0.25\x14Event\x14\x00",
                ["Event", "Beat"],
                ["00:00:00.250", "00:00:01.500"],
                [8, 48],
                0,
            ),
        ],
    )
    def test_edf_subsecond_start(
        self,
        tmp_path,
        has_signal,
        first_tal,
        comments,
        onset_times,
        samples,
        microsecond,
    ):
        """The start time has the fraction, and onsets count from that start."""
        n_sig = 1 + has_signal
        record_fields = [
            ("0", 8),
            ("", 80),
            ("", 80),
            ("01.01.00", 8),
            ("00.00.00", 8),
            (str(256 * (n_sig + 1)), 8),
            ("EDF+C", 44),
            ("2", 8),
            ("1", 8),
            (str(n_sig), 4),
        ]
        signal_fields = [
            (["ECG", "EDF Annotations"], 16),
            (["", ""], 80),
            (["mV", ""], 8),
            (["-32767", "-1"], 8),
            (["32767", "1"], 8),
            (["-32767", "-32768"], 8),
            (["32767", "32767"], 8),
            (["", ""], 80),
            (["32", "32"], 8),
            (["", ""], 32),
        ]
        header = "".join(value.ljust(width) for value, width in record_fields)
        for values, width in signal_fields:
            header += "".join(value.ljust(width) for value in values[-n_sig:])
        # The beat is 1.25 s after the first sample
        ecg = np.zeros((2, 32), dtype="<i2")
        ecg[1, 8] = 1
        tals = [first_tal, b"+1.25\x14\x14\x00+1.5\x14Beat\x14\x00"]
        edf_file = tmp_path / "subsecond.edf"
        with edf_file.open("wb") as f:
            f.write(header.encode())
            for ecg_block, tal in zip(ecg, tals):
                f.write(ecg_block.tobytes() if has_signal else b"")
                f.write(tal.ljust(64, b"\x00"))

        info = rdedfann(str(edf_file), fs=32)
        assert info["comment"] == comments
        assert info["onset_time"] == onset_times
        assert info["sample_num"] == samples
        annotation = rdedfann(str(edf_file), info_only=False, record_only=True, fs=32)
        np.testing.assert_array_equal(annotation.sample, samples)

        start = datetime.datetime(2000, 1, 1, 0, 0, 0, microsecond)
        metadata = read_edf(str(edf_file), header_only=True)
        assert metadata["base_date"] == start.date()
        assert metadata["base_time"] == start.time()
        if has_signal:
            record = read_edf(str(edf_file))
            assert record.base_datetime == start
            wfdb.write_record(tmp_path / "subsecond", record)
            header = wfdb.read_header(tmp_path / "subsecond.hea")
            assert header.base_datetime == start

    @pytest.mark.parametrize(
        "first_tal, event_tal, expected",
        [
            (b"+0.25\x14\x14\x00", b"+0.2499\x14NegZero\x14\x00", "00:00:00.000"),
            (b"+0.25\x14\x14\x00", b"+60.2499\x14Minute\x14\x00", "00:01:00.000"),
            (b"+0.25\x14\x14\x00", b"+3600.2496\x14Hour\x14\x00", "01:00:00.000"),
            (b"+0.9999\x14\x14\x00", b"-59.0\x14NegMin\x14\x00", "-00:01:00.000"),
        ],
    )
    def test_rdedfann_onset_time_carries_rounded_milliseconds(
        self, tmp_path, first_tal, event_tal, expected
    ):
        """Carry millisecond rounding into seconds, minutes, and hours."""
        record_fields = [
            ("0", 8),
            ("", 80),
            ("", 80),
            ("01.01.00", 8),
            ("00.00.00", 8),
            ("512", 8),
            ("EDF+C", 44),
            ("2", 8),
            ("1", 8),
            ("1", 4),
        ]
        signal_fields = [
            ("EDF Annotations", 16),
            ("", 80),
            ("", 8),
            ("-1", 8),
            ("1", 8),
            ("-32768", 8),
            ("32767", 8),
            ("", 80),
            ("64", 8),
            ("", 32),
        ]
        header = "".join(value.ljust(width) for value, width in record_fields)
        header += "".join(value.ljust(width) for value, width in signal_fields)
        edf_file = tmp_path / "onset_rollover.edf"
        with edf_file.open("wb") as f:
            f.write(header.encode())
            f.write(first_tal.ljust(128, b"\x00"))
            f.write(event_tal.ljust(128, b"\x00"))

        info = rdedfann(str(edf_file), fs=100)
        assert info["onset_time"] == [expected]

    def test_rdedfann_annotation_only_requires_fs(self):
        """Annotation-only records have no implicit sample rate."""
        source = "sample-data/test_edfann.edf"
        metadata = read_edf(source, header_only=True, rdedfann_flag=True)
        assert metadata["fs"] is None
        assert metadata["sig_len"] == 0
        assert metadata["n_sig"] == 0
        with pytest.raises(ValueError, match="no signal channels"):
            read_edf(source)
        info = rdedfann(source)
        assert info["fs"] is None
        assert info["sample_num"] and all(
            sample is None for sample in info["sample_num"]
        )
        with pytest.raises(ValueError, match="fs is required"):
            rdedfann(source, info_only=False, record_only=True)
        with_rate = rdedfann(source, fs=32)
        assert with_rate["fs"] == 32
        assert len(with_rate["sample_num"]) == len(info["sample_num"])
        assert all(isinstance(sample, int) for sample in with_rate["sample_num"])
        annotation = rdedfann(source, info_only=False, record_only=True, fs=32)
        assert annotation.fs == 32

    @pytest.mark.parametrize(
        "signal_rate, annotation_capacity, expected_samples",
        [
            (100, 60, [37, 150]),
            (200, 30, [74, 300]),
            (256, 30, [95, 384]),
        ],
    )
    def test_edf_annotations_do_not_set_signal_rate(
        self, tmp_path, signal_rate, annotation_capacity, expected_samples
    ):
        """Annotation text capacity does not downsample physiologic signals."""
        record_fields = [
            ("0", 8),
            ("", 80),
            ("", 80),
            ("01.01.00", 8),
            ("00.00.00", 8),
            ("768", 8),
            ("EDF+C", 44),
            ("2", 8),
            ("1", 8),
            ("2", 4),
        ]
        signal_fields = [
            (["ECG", "EDF Annotations"], 16),
            (["", ""], 80),
            (["mV", ""], 8),
            (["-32767", "-1"], 8),
            (["32767", "1"], 8),
            (["-32767", "-32768"], 8),
            (["32767", "32767"], 8),
            (["", ""], 80),
            ([str(signal_rate), str(annotation_capacity)], 8),
            (["", ""], 32),
        ]
        header = "".join(value.ljust(width) for value, width in record_fields)
        for values, width in signal_fields:
            header += "".join(value.ljust(width) for value in values)
        samples = np.arange(2 * signal_rate, dtype="<i2")
        first_tals = b"+0\x14\x14\x00+0.37\x15.0\x14First\x14\x00"
        second_tals = b"+1\x14\x14\x00+1.5\x15.0\x14Second\x14\x00"
        block_bytes = 2 * annotation_capacity
        data = (
            samples[:signal_rate].tobytes()
            + first_tals.ljust(block_bytes, b"\x00")
            + samples[signal_rate:].tobytes()
            + second_tals.ljust(block_bytes, b"\x00")
        )
        edf_file = tmp_path / "ecg_with_annotations.edf"
        edf_file.write_bytes(header.encode() + data)

        metadata = read_edf(str(edf_file), header_only=True)
        assert metadata["fs"] == signal_rate
        assert metadata["sig_len"] == 2 * signal_rate
        assert metadata["n_sig"] == 1
        assert metadata["sig_name"] == ["ECG"]
        record = read_edf(str(edf_file))
        assert record.fs == signal_rate
        assert record.samps_per_frame == [1]
        assert record.sig_len == 2 * signal_rate
        assert record.sig_name == ["ECG"]
        np.testing.assert_array_equal(record.p_signal[:, 0], samples)
        info = rdedfann(str(edf_file))
        assert info["fs"] == signal_rate
        assert info["sample_num"] == expected_samples
        assert info["comment"] == ["First", "Second"]
        annotation = rdedfann(str(edf_file), info_only=False, record_only=True)
        np.testing.assert_array_equal(annotation.sample, expected_samples)

    def test_rdedfann_uses_fastest_signal_rate_for_mixed_rates(self, tmp_path):
        """WFDB annotations retain onset timing across mixed signal rates."""
        plt = pytest.importorskip("matplotlib.pyplot")
        record_fields = [
            ("0", 8),
            ("", 80),
            ("", 80),
            ("01.01.00", 8),
            ("00.00.00", 8),
            ("1024", 8),
            ("EDF+C", 44),
            ("2", 8),
            ("1", 8),
            ("3", 4),
        ]
        signal_fields = [
            (["ECG", "EEG", "EDF Annotations"], 16),
            (["", "", ""], 80),
            (["mV", "mV", ""], 8),
            (["-32767", "-32767", "-1"], 8),
            (["32767", "32767", "1"], 8),
            (["-32767", "-32767", "-32768"], 8),
            (["32767", "32767", "32767"], 8),
            (["", "", ""], 80),
            (["256", "100", "30"], 8),
            (["", "", ""], 32),
        ]
        header = "".join(value.ljust(width) for value, width in record_fields)
        for values, width in signal_fields:
            header += "".join(value.ljust(width) for value in values)
        ecg = np.arange(512, dtype="<i2")
        eeg = np.arange(200, dtype="<i2")
        first_tals = b"+0\x14\x14\x00+0.37\x14First\x14\x00"
        second_tals = b"+1\x14\x14\x00+1.5\x14Second\x14\x00"
        data = (
            ecg[:256].tobytes()
            + eeg[:100].tobytes()
            + first_tals.ljust(60, b"\x00")
            + ecg[256:].tobytes()
            + eeg[100:].tobytes()
            + second_tals.ljust(60, b"\x00")
        )
        edf_file = tmp_path / "mixed_rates.edf"
        edf_file.write_bytes(header.encode() + data)

        record = read_edf(str(edf_file), rdedfann_flag=True)
        assert record.fs == 4
        assert record.samps_per_frame == [64, 25]
        info = rdedfann(str(edf_file))
        assert info["fs"] == 256
        assert info["sample_num"] == [95, 384]
        annotation = rdedfann(str(edf_file), info_only=False, record_only=True)
        assert annotation.fs == 256
        np.testing.assert_array_equal(annotation.sample, [95, 384])
        annotation.wrann(write_fs=True, write_dir=str(tmp_path))
        written = rdann(str(tmp_path / "mixed_rates"), "atr")
        assert written.fs == 256
        np.testing.assert_array_equal(written.sample, [95, 384])

        record.wrsamp(write_dir=str(tmp_path))
        written_record = rdrecord(str(tmp_path / "mixed_rates"))
        assert written_record.fs == 4
        fig = plot_wfdb(written_record, written, time_units="samples", return_fig=True)
        plt.close(fig)
        annotations = fig.axes[0].lines[1]
        np.testing.assert_allclose(annotations.get_xdata(), [95 / 64, 6])
        np.testing.assert_allclose(
            annotations.get_ydata(), written_record.p_signal[[1, 6], 0]
        )
        assert annotations.get_xdata()[-1] < written_record.sig_len

        fig = plot_wfdb(written_record, written, time_units="seconds", return_fig=True)
        plt.close(fig)
        np.testing.assert_allclose(fig.axes[0].lines[1].get_xdata(), [95 / 256, 1.5])

        overridden = rdedfann(str(edf_file), fs=1000)
        assert overridden["fs"] == 1000
        assert overridden["sample_num"] == [370, 1500]

    def test_rdedfann_ignores_physical_calibration(self, tmp_path):
        """Annotation bytes have the same meaning with different EDF scales."""
        source = "sample-data/test_edfann.edf"
        expected = rdedfann(source)
        data = bytearray(Path(source).read_bytes())
        n_sig = int(data[252:256])
        labels = [
            data[256 + 16 * i : 256 + 16 * (i + 1)].decode().strip()
            for i in range(n_sig)
        ]
        channel = labels.index("EDF Annotations")
        physical_min = 256 + n_sig * (16 + 80 + 8) + 8 * channel
        physical_max = physical_min + 8 * n_sig
        data[physical_min : physical_min + 8] = b"-1".ljust(8, b" ")
        data[physical_max : physical_max + 8] = b"1".ljust(8, b" ")
        altered = tmp_path / "scaled_ann.edf"
        altered.write_bytes(data)

        assert rdedfann(str(altered)) == expected

    @pytest.mark.parametrize(
        "comment, wire_encoding, override",
        [
            ("Event", "utf-8", None),
            ("Schlaf ä – Wach", "utf-8", None),
            ("Schlaf ä", "iso8859-1", "iso8859-1"),
        ],
    )
    def test_rdedfann_with_mixed_rate_signal(
        self, tmp_path, comment, wire_encoding, override
    ):
        """Decode annotation bytes without averaging or garbling UTF-8 text."""
        n_sig = 2
        record_fields = [
            ("0", 8),
            ("", 80),
            ("", 80),
            ("01.01.00", 8),
            ("00.00.00", 8),
            (str(256 * (n_sig + 1)), 8),
            ("EDF+C", 44),
            ("1", 8),
            ("1", 8),
            (str(n_sig), 4),
        ]
        signal_fields = [
            (["ECG", "EDF Annotations"], 16),
            (["", ""], 80),
            (["mV", ""], 8),
            (["-1", "-1"], 8),
            (["1", "1"], 8),
            (["-32768", "-32768"], 8),
            (["32767", "32767"], 8),
            (["", ""], 80),
            (["4", "64"], 8),
            (["", ""], 32),
        ]
        header = "".join(value.ljust(width) for value, width in record_fields)
        for values, width in signal_fields:
            header += "".join(value.ljust(width) for value in values)
        annotation = f"+0\x14\x14\x00+1\x15.5\x14{comment}\x14\x00".encode(
            wire_encoding
        )
        samples = np.array([1, 2, 3, 4], dtype="<i2").tobytes()
        edf_file = tmp_path / "mixed_rate_ann.edf"
        edf_file.write_bytes(header.encode() + samples + annotation.ljust(128, b"\x00"))

        info = rdedfann(str(edf_file), encoding=override)
        assert info["comment"] == [comment]
        assert info["duration"] == [0.5]

    def test_rdedfann_keeps_local_file(self, tmp_path):
        """The delete_file option does not remove a local EDF file."""
        source = "sample-data/test_edfann.edf"
        local_file = tmp_path / "test_edfann.edf"
        shutil.copyfile(source, local_file)
        rdedfann(str(local_file), delete_file=True)
        assert local_file.exists()

    def test_rdedfann_deletes_download(self, tmp_path, monkeypatch):
        """Delete a downloaded EDF file when requested."""
        local_file = tmp_path / "test_edfann.edf"
        shutil.copyfile("sample-data/test_edfann.edf", local_file)

        def read_local_file(record_name, **kwargs):
            kwargs.pop("pn_dir")
            return read_edf(record_name, **kwargs)

        monkeypatch.setattr("wfdb.io.convert.edf.read_edf", read_local_file)
        with pytest.warns(FutureWarning, match="pn_dir is deprecated"):
            rdedfann(str(local_file), pn_dir="example")
        assert not local_file.exists()

    def test_edf_uniform(self):
        """Uniform EDF data matches its header scale and source WFDB record."""
        source = "sample-data/n16.edf"
        mit = rdrecord("sample-data/n16")
        edf = read_edf(source)

        assert_shared_record_metadata(mit, edf)
        assert edf.adc_res == [16] * 5
        assert edf.adc_gain == mit.adc_gain
        assert edf.baseline == mit.baseline
        physical_lsb = assert_edf_header_calibration(edf, source)
        np.testing.assert_allclose(
            edf.p_signal, mit.p_signal, rtol=0, atol=physical_lsb.min() / 4
        )
        assert edf.checksum[0] == -9172
        assert edf.checksum == [
            int(channel.sum() + 32768) % 65536 - 32768 for channel in edf.adc().T
        ]

    def test_edf_non_uniform(self):
        """Mixed-rate EDF data follows its header despite legacy offsets."""
        source = "sample-data/wave_4.edf"
        mit = rdrecord("sample-data/wave_4")
        edf = read_edf(source)

        assert_shared_record_metadata(mit, edf)
        assert edf.fmt == ["32"] * edf.n_sig
        assert edf.adc_gain[-1] > 0  # Inverted temperature channel
        physical_lsb = assert_edf_header_calibration(edf, source)
        for channel in range(edf.n_sig):
            finite = np.isfinite(mit.p_signal[:, channel])
            if not finite.any():
                # The legacy WFDB record marks all HRV samples as missing.
                continue
            # The older EDF converter can differ by up to two digital steps.
            np.testing.assert_allclose(
                edf.p_signal[finite, channel],
                mit.p_signal[finite, channel],
                rtol=0,
                atol=2 * physical_lsb[channel] + 1e-12,
            )

    def test_float_checksum(self, tmp_path):
        """Checksums sum converted digital samples rather than physical values."""
        # Two channels of ten digital samples, each with physical value 0.2.
        n_sig = 2
        record_fields = [
            ("0", 8),
            ("", 80),
            ("", 80),
            ("01.01.00", 8),
            ("00.00.00", 8),
            (str(256 * (n_sig + 1)), 8),
            ("", 44),
            ("1", 8),
            ("1", 8),
            (str(n_sig), 4),
        ]
        signal_fields = [
            ("x", 16),
            ("", 80),
            ("mV", 8),
            ("-3276.8", 8),
            ("3276.7", 8),
            ("-32768", 8),
            ("32767", 8),
            ("", 80),
            ("10", 8),
            ("", 32),
        ]
        header = "".join(value.ljust(width) for value, width in record_fields)
        for value, width in signal_fields:
            header += value.ljust(width) * n_sig
        edf_file = tmp_path / "float.edf"
        samples = np.full(10 * n_sig, 2, "<i2")
        edf_file.write_bytes(header.encode() + samples.tobytes())

        record = read_edf(str(edf_file))
        np.testing.assert_allclose(record.p_signal, 0.2)
        assert record.checksum == [20, 20]
        np.testing.assert_array_equal(record.adc(), 2)

    def test_edf_mixed_rate_scaling(self, tmp_path):
        """Average high-rate samples before applying the physical scale."""
        n_sig = 2
        record_fields = [
            ("0", 8),
            ("", 80),
            ("", 80),
            ("01.01.00", 8),
            ("00.00.00", 8),
            (str(256 * (n_sig + 1)), 8),
            ("", 44),
            ("2", 8),
            ("1", 8),
            (str(n_sig), 4),
        ]
        signal_fields = [
            (["fast", "slow"], 16),
            (["", ""], 80),
            (["mV", "mV"], 8),
            (["0", "0"], 8),
            (["50", "50"], 8),
            (["0", "0"], 8),
            (["100", "100"], 8),
            (["", ""], 80),
            (["2", "1"], 8),
            (["", ""], 32),
        ]
        header = "".join(value.ljust(width) for value, width in record_fields)
        for values, width in signal_fields:
            header += "".join(value.ljust(width) for value in values)
        edf_file = tmp_path / "mixed.edf"
        samples = np.array([2, 4, 10, 6, 8, 20], dtype="<i2")
        edf_file.write_bytes(header.encode() + samples.tobytes())

        record = read_edf(str(edf_file))
        assert record.samps_per_frame == [2, 1]
        np.testing.assert_allclose(record.p_signal, [[1.5, 5], [3.5, 10]])
        np.testing.assert_array_equal(record.adc(), [[3, 10], [7, 20]])
        assert record.checksum == [10, 30]

    def test_edf_fractional_baseline(self, tmp_path):
        """EDF physical extrema map exactly, even with a fractional offset."""
        record_fields = [
            ("0", 8),
            ("", 80),
            ("", 80),
            ("01.01.00", 8),
            ("00.00.00", 8),
            ("512", 8),
            ("", 44),
            ("1", 8),
            ("1", 8),
            ("1", 4),
        ]
        signal_fields = [
            ("ECG", 16),
            ("", 80),
            ("mV", 8),
            ("-100", 8),
            ("100", 8),
            ("-32768", 8),
            ("32767", 8),
            ("", 80),
            ("2", 8),
            ("", 32),
        ]
        header = "".join(value.ljust(width) for value, width in record_fields)
        header += "".join(value.ljust(width) for value, width in signal_fields)
        edf_file = tmp_path / "fractional_baseline.edf"
        edf_file.write_bytes(
            header.encode() + np.array([-32768, 32767], dtype="<i2").tobytes()
        )

        record = read_edf(str(edf_file))
        np.testing.assert_allclose(record.p_signal[:, 0], [-100, 100])
        assert record.fmt == ["32"]
        record.wrsamp(write_dir=str(tmp_path))
        np.testing.assert_allclose(
            rdrecord(str(tmp_path / "fractional_baseline")).p_signal,
            record.p_signal,
            atol=1 / record.adc_gain[0],
            rtol=0,
        )

    @pytest.mark.parametrize(
        "samples, expected_fmt, expected_digital",
        [
            ([-32768, 32767], "32", [32767, -32768]),
            ([0, 1], "16", [-1, -2]),
        ],
    )
    def test_edf_inverted_range_can_be_written(
        self, tmp_path, samples, expected_fmt, expected_digital
    ):
        """Reflect inverted EDF samples without changing physical values."""
        record_fields = [
            ("0", 8),
            ("", 80),
            ("", 80),
            ("01.01.00", 8),
            ("00.00.00", 8),
            ("512", 8),
            ("", 44),
            ("1", 8),
            ("1", 8),
            ("1", 4),
        ]
        signal_fields = [
            ("temperature", 16),
            ("", 80),
            ("degreeC", 8),
            ("1", 8),
            ("0", 8),
            ("-32768", 8),
            ("32767", 8),
            ("", 80),
            ("2", 8),
            ("", 32),
        ]
        header = "".join(value.ljust(width) for value, width in record_fields)
        header += "".join(value.ljust(width) for value, width in signal_fields)
        edf_file = tmp_path / "inverted.edf"
        edf_file.write_bytes(header.encode() + np.array(samples, dtype="<i2").tobytes())

        record = read_edf(str(edf_file))
        assert record.adc_gain == [65535.0]
        assert record.fmt == [expected_fmt]
        assert record.baseline == [-32768]
        np.testing.assert_allclose(
            record.p_signal[:, 0], [(32767 - sample) / 65535 for sample in samples]
        )
        np.testing.assert_array_equal(record.adc()[:, 0], expected_digital)
        assert record.checksum == [(sum(expected_digital) + 32768) % 65536 - 32768]

        record.wrsamp(write_dir=str(tmp_path))
        np.testing.assert_allclose(
            rdrecord(str(tmp_path / "inverted")).p_signal,
            record.p_signal,
            atol=1 / record.adc_gain[0],
            rtol=0,
        )

    def test_wave_4_inverted_channel_can_be_written(self, tmp_path):
        """Write the mixed-rate example with its inverted temperature scale."""
        record = read_edf("sample-data/wave_4.edf")
        channel = record.sig_name.index("DEV_Temperature")
        assert record.adc_gain[channel] > 0
        original = record.p_signal[:100].copy()
        record.p_signal = record.p_signal[:100]
        record.sig_len = 100

        record.wrsamp(write_dir=str(tmp_path))
        written = rdrecord(str(tmp_path / "wave_4"))
        tolerance = max(1 / gain for gain in record.adc_gain)
        np.testing.assert_allclose(written.p_signal, original, atol=tolerance, rtol=0)

    @pytest.mark.parametrize(
        "digital_min, digital_max, expected_res",
        [(-32768, 32767, 16), (-2048, 2047, 12)],
    )
    def test_edf_adc_res(self, tmp_path, digital_min, digital_max, expected_res):
        """The inclusive EDF digital range determines ADC resolution."""
        record_fields = [
            ("0", 8),
            ("", 80),
            ("", 80),
            ("01.01.00", 8),
            ("00.00.00", 8),
            ("512", 8),
            ("", 44),
            ("1", 8),
            ("1", 8),
            ("1", 4),
        ]
        signal_fields = [
            ("ECG", 16),
            ("", 80),
            ("mV", 8),
            ("-1", 8),
            ("1", 8),
            (str(digital_min), 8),
            (str(digital_max), 8),
            ("", 80),
            ("2", 8),
            ("", 32),
        ]
        header = "".join(value.ljust(width) for value, width in record_fields)
        header += "".join(value.ljust(width) for value, width in signal_fields)
        samples = np.array([digital_min, digital_max], dtype="<i2")
        edf_file = tmp_path / "resolution.edf"
        edf_file.write_bytes(header.encode() + samples.tobytes())

        record = read_edf(str(edf_file))
        assert record.adc_res == [expected_res]
        np.testing.assert_allclose(record.p_signal[:, 0], [-1, 1])

    def test_edf_round_trip_has_no_digital_offset(self, tmp_path):
        """Reading a converted WFDB record does not shift every sample."""
        output = tmp_path / "100.edf"
        wfdb_to_edf("sample-data/100", sampto=3600, output_filename=str(output))

        original = rdrecord("sample-data/100", sampto=3600)
        converted = read_edf(str(output))
        assert converted.fs == 360
        assert isinstance(converted.fs, int)
        assert converted.sig_len == original.sig_len
        np.testing.assert_allclose(converted.p_signal, original.p_signal, atol=1e-10)

    def test_read_edf_record_can_be_written(self, tmp_path):
        """The baseline of a converted record satisfies WFDB field checks."""
        edf_path = tmp_path / "100.edf"
        wfdb_to_edf(
            "sample-data/100", sampto=100, channels=[0], output_filename=str(edf_path)
        )

        record = read_edf(str(edf_path))
        assert isinstance(record.baseline, list)
        record.wrsamp(write_dir=str(tmp_path))

        written = rdrecord(str(tmp_path / "100"))
        np.testing.assert_allclose(written.p_signal[:100], record.p_signal[:100])

    def test_edf_mixed_rate_uses_consistent_frame_count(self, tmp_path):
        """Read a converted file with fractional fs and varied sample rates."""
        output = tmp_path / "drive02.edf"
        wfdb_to_edf("sample-data/drive02", sampto=1000, output_filename=str(output))

        record = read_edf(str(output))
        assert record.fs == 15.5
        assert isinstance(record.fs, float)
        assert record.samps_per_frame == [32, 2, 1, 1, 2]
        assert record.sig_len == 1085
        assert record.p_signal.shape == (1085, 5)
        header = read_edf(str(output), header_only=True)
        assert header["fs"] == record.fs
        assert header["sig_len"] == record.sig_len

    def test_wfdb_to_edf_interleaves_blocks(self, tmp_path):
        """Write each channel's samples once per EDF data block."""
        output = tmp_path / "copy.edf"
        wfdb_to_edf("sample-data/100", sampto=3601, output_filename=str(output))
        digital = rdrecord("sample-data/100", sampto=3601).adc()
        padding = np.full(3599, -32768)
        first_block = np.concatenate((digital[:3600, 0], digital[:3600, 1]))
        # Each signal's part of the last block is padded where it ends, as
        # mit2edf does, so the second signal starts at its usual offset
        last_block = np.concatenate(
            (digital[3600:, 0], padding, digital[3600:, 1], padding)
        )
        raw = np.frombuffer(output.read_bytes()[256 * 3 :], dtype="<i2")

        np.testing.assert_array_equal(raw, np.concatenate((first_block, last_block)))

    def test_wfdb_to_edf_mixed_rate_blocks(self, tmp_path):
        """Write many blocks without keeping copies of all the samples."""
        path = "sample-data/drive02"
        output = tmp_path / "drive02.edf"
        # 200 full ten-second blocks at 15.5 Hz, then one frame.
        stop = 200 * 155 + 1
        tracemalloc.start()
        try:
            wfdb_to_edf(path, sampto=stop, output_filename=output)
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        # Padding and concatenating all the blocks used over 38 MiB.
        assert peak < 32 * 2**20

        # Each signal has its own sample rate and its own padding in the last block.
        record = wfdb.read_record(path, layout="expanded", kind="digital", stop=stop)
        counts = 155 * np.array(record.signals.samples_per_frame)
        samples = np.fromfile(output, dtype="<i2", offset=256 * (len(counts) + 1))
        blocks = samples.reshape(201, sum(counts))
        signals = np.split(blocks, np.cumsum(counts)[:-1], axis=1)
        for signal, expected in zip(signals, record.signals.values):
            values = signal.ravel()
            np.testing.assert_array_equal(values[: len(expected)], expected)
            np.testing.assert_array_equal(values[len(expected) :], -32768)

    def test_wfdb_to_edf_partial_last_block_round_trip(self, tmp_path):
        """Every signal reads back after a last block that is not full."""
        output = tmp_path / "100.edf"
        wfdb_to_edf("sample-data/100", sampto=3700, output_filename=str(output))

        original = rdrecord("sample-data/100", sampto=3700)
        converted = read_edf(str(output))
        np.testing.assert_allclose(
            converted.p_signal[:3700], original.p_signal, atol=1e-10
        )

    @pytest.mark.parametrize(
        "fs, n_sig, block_frames, duration",
        [
            # The block duration is a whole number of seconds
            (500, 12, 500, b"1"),
            # Ten seconds or one second would exceed the largest EDF block
            (5000, 12, 500, b"0.1"),
            # 51 / 512 s does not fit in the header field, but 480 / 512 s does
            (512, 64, 480, b"0.9375"),
            (2048, 256, 96, b"0.046875"),
            # Ten seconds is not a whole number of frames
            (0.25, 1, 3, b"12"),
            # No block duration is exact, so it is rounded to fit
            (62.4725, 1, 625, b"10.0044"),
        ],
    )
    def test_wfdb_to_edf_block_duration(
        self, tmp_path, fs, n_sig, block_frames, duration
    ):
        """The block duration in the header gives the sampling frequency."""
        n_frames = block_frames + 1
        sig = np.arange(n_frames * n_sig, dtype=np.int64).reshape(-1, n_sig) % 1000
        wrsamp(
            "rate",
            fs=fs,
            units=["mV"] * n_sig,
            sig_name=[f"s{i}" for i in range(n_sig)],
            d_signal=sig,
            fmt=["16"] * n_sig,
            adc_gain=[200.0] * n_sig,
            baseline=[0] * n_sig,
            write_dir=str(tmp_path),
        )
        output = tmp_path / "rate.edf"
        wfdb_to_edf(str(tmp_path / "rate"), output_filename=str(output))

        header = output.read_bytes()[:256]
        assert int(header[236:244]) == 2
        assert header[244:252].rstrip() == duration
        record = read_edf(str(output))
        assert record.fs == pytest.approx(fs, rel=1e-6)
        assert record.sig_len == 2 * block_frames
        np.testing.assert_allclose(record.p_signal[:n_frames], sig / 200, atol=1e-3)

    def test_wfdb_to_edf_rejects_samples_beyond_16_bits(self, tmp_path):
        """Values that EDF cannot store raise an error instead of wrapping."""
        sig = np.array([[0], [50000], [-70000], [100]], dtype=np.int32)
        wrsamp(
            "wide",
            fs=250,
            units=["mV"],
            sig_name=["ECG"],
            d_signal=sig,
            fmt=["32"],
            adc_gain=[1000.0],
            baseline=[0],
            write_dir=str(tmp_path),
        )
        output = tmp_path / "wide.edf"

        with pytest.raises(ValueError, match="signal 'ECG' has digital values"):
            wfdb_to_edf(str(tmp_path / "wide"), output_filename=str(output))
        assert not output.exists()

    @pytest.mark.parametrize("fmt", ["80", "212", "16", "24", "32"])
    @pytest.mark.parametrize("samples_per_frame", [None, [2, 1]])
    def test_wfdb_to_edf_missing_samples(self, tmp_path, fmt, samples_per_frame):
        """Missing samples are written as -32768, as mit2edf does."""
        a = np.array([0.1, np.nan, -0.2, 0.3])
        b = np.array([0.2, 0.4, np.nan, 0.5])
        values = np.column_stack([a, b]) if samples_per_frame is None else [a, b[1:3]]
        path = tmp_path / "missing"
        wfdb.write_signals(
            path,
            values,
            fs=100,
            kind="physical",
            formats=fmt,
            channel_names=["a", "b"],
            units=["mV", "mV"],
            samples_per_frame=samples_per_frame,
            adc_gain=[100.0, 100.0],
            baseline=[0, 0],
        )
        output = tmp_path / "missing.edf"
        wfdb_to_edf(str(path), output_filename=str(output))

        # The only data block holds every sample of a, then every sample of b
        samples = np.fromfile(output, dtype="<i2", offset=256 * 3)
        if samples_per_frame is None:
            out_a, out_b = samples.reshape(2, -1)
            expected_b = [20, 40, -32768, 50]
        else:
            out_a, out_b = np.split(samples, [len(samples) // 3 * 2])
            expected_b = [40, -32768]
        np.testing.assert_array_equal(out_a[:4], [10, -32768, -20, 30])
        np.testing.assert_array_equal(out_b[: len(expected_b)], expected_b)

    @pytest.mark.parametrize(
        ("signal_line", "dtype"),
        [
            ("16", "<i2"),
            ("16 200", "<i2"),
            ("16 200 0", "<i2"),
            ("16 200 12", "<i2"),
            ("16 200 0 0", "<i2"),
            ("32 200", "<i4"),
            ("24 200 24", "<i4"),
            ("32 200 32", "<i4"),
        ],
    )
    def test_wfdb_to_edf_optional_fields_omitted(self, tmp_path, signal_line, dtype):
        """Records without an ADC resolution, ADC zero or description convert."""
        sig = np.arange(-50, 50) * 3
        (tmp_path / "short.hea").write_text(
            f"short 1 100 100\nshort.dat {signal_line}\n"
        )
        samples = sig.astype(dtype)
        if signal_line.startswith("24"):
            # Format 24 packs the three low bytes of each sample
            samples = samples.view(np.uint8).reshape(-1, 4)[:, :3]
        (tmp_path / "short.dat").write_bytes(samples.tobytes())
        output = str(tmp_path / "short.edf")
        wfdb_to_edf(str(tmp_path / "short"), output_filename=output)

        record = read_edf(output)
        np.testing.assert_allclose(record.p_signal[:100, 0], sig / 200, atol=1e-3)

    @pytest.mark.parametrize("adc_gain", [0.003, 0.01, 200, 1e6, 1e9, 32768 / 1.23e-5])
    def test_wfdb_to_edf_physical_range(self, tmp_path, adc_gain):
        """The physical range fits its header fields for any gain."""
        sig = np.arange(-1000, 1000, 10).reshape(-1, 1)
        wrsamp(
            "gain",
            fs=100,
            units=["V"],
            sig_name=["sig"],
            d_signal=sig,
            fmt=["16"],
            adc_gain=[adc_gain],
            baseline=[0],
            write_dir=str(tmp_path),
        )
        output = str(tmp_path / "gain.edf")
        wfdb_to_edf(str(tmp_path / "gain"), output_filename=output)

        # Four digits are the fewest that fit next to a sign and an exponent
        record = read_edf(output)
        np.testing.assert_allclose(
            record.p_signal[: len(sig)], sig / adc_gain, rtol=1e-3, atol=1 / adc_gain
        )

    def test_wfdb_to_edf_writes_start_datetime(self, tmp_path, capsys):
        """The start date and time of the record go into the EDF header."""
        output = tmp_path / "03700181.edf"
        wfdb_to_edf(
            "sample-data/03700181",
            sampto=1250,
            output_filename=str(output),
            edf_plus=True,
        )

        header = output.read_bytes()[:256]
        assert header[88:168].rstrip() == b"Startdate 15-AUG-1994"
        assert header[168:176] == b"15.08.94"
        assert header[176:184] == b"17.27.45"
        assert "requires start date" not in capsys.readouterr().out

    def test_wfdb_to_edf_writes_start_time_without_date(self, tmp_path, capsys):
        """A start time without a date is kept, with the default date."""
        wrsamp(
            "timeonly",
            fs=250,
            units=["mV"],
            sig_name=["ECG"],
            d_signal=np.zeros((10, 1), dtype=np.int16),
            fmt=["16"],
            adc_gain=[200.0],
            baseline=[0],
            base_time=datetime.time(8, 5, 3),
            write_dir=str(tmp_path),
        )
        output = tmp_path / "timeonly.edf"
        wfdb_to_edf(
            str(tmp_path / "timeonly"), output_filename=str(output), edf_plus=True
        )

        header = output.read_bytes()[:256]
        assert header[88:168].rstrip() == b"Startdate not recorded"
        assert header[168:176] == b"01.01.85"
        assert header[176:184] == b"08.05.03"
        assert "requires start date" in capsys.readouterr().out

    @pytest.mark.parametrize("year", [1975, 2085, 2150])
    def test_wfdb_to_edf_start_year_outside_two_digit_range(self, tmp_path, year):
        """A year outside 1985 to 2084 is "yy" in the date field and reads back."""
        wrsamp(
            "outside",
            fs=250,
            units=["mV"],
            sig_name=["ECG"],
            d_signal=np.zeros((10, 1), dtype=np.int16),
            fmt=["16"],
            adc_gain=[200.0],
            baseline=[0],
            base_time=datetime.time(8, 5, 3),
            base_date=datetime.date(year, 3, 4),
            write_dir=str(tmp_path),
        )
        output = tmp_path / "outside.edf"
        wfdb_to_edf(
            str(tmp_path / "outside"), output_filename=str(output), edf_plus=True
        )

        header = output.read_bytes()[:256]
        assert header[88:168].rstrip() == f"Startdate 04-MAR-{year}".encode()
        assert header[168:176] == b"04.03.yy"
        record = read_edf(str(output))
        assert record.base_date == datetime.date(year, 3, 4)
        assert record.base_time == datetime.time(8, 5, 3)

    @pytest.mark.parametrize(
        "year, year_field",
        [(1985, b"85"), (1999, b"99"), (2000, b"00"), (2070, b"70"), (2084, b"84")],
    )
    def test_wfdb_to_edf_start_year_two_digits(self, tmp_path, year, year_field):
        """A year from 1985 to 2084 has two digits in the date field and reads back."""
        wrsamp(
            "inside",
            fs=250,
            units=["mV"],
            sig_name=["ECG"],
            d_signal=np.zeros((10, 1), dtype=np.int16),
            fmt=["16"],
            adc_gain=[200.0],
            baseline=[0],
            base_time=datetime.time(8, 5, 3),
            base_date=datetime.date(year, 12, 31),
            write_dir=str(tmp_path),
        )
        output = tmp_path / "inside.edf"
        wfdb_to_edf(str(tmp_path / "inside"), output_filename=str(output))

        assert output.read_bytes()[168:176] == b"31.12." + year_field
        assert read_edf(str(output)).base_date == datetime.date(year, 12, 31)


class TestCsvToWfdb:
    """Tests for the io.convert.csv module."""

    def test_write_dir(self, tmp_path):
        """Call the function with the write_dir argument."""
        test_dir = str(tmp_path)
        record_100_csv = "sample-data/100.csv"
        # Load 100.dat file for comparison to 100.csv file
        record_100_dat = rdrecord("sample-data/100", physical=True)

        csv_to_wfdb(
            file_name=record_100_csv,
            fs=360,
            units="mV",
            write_dir=test_dir,
        )

        # Check if the output files are created in the specified directory
        base_name = os.path.splitext(os.path.basename(record_100_csv))[0]
        expected_dat_file = os.path.join(test_dir, f"{base_name}.dat")
        expected_hea_file = os.path.join(test_dir, f"{base_name}.hea")

        assert os.path.exists(expected_dat_file)
        assert os.path.exists(expected_hea_file)

        # Check that newly written file matches the 100.dat file
        record_write = rdrecord(os.path.join(test_dir, base_name))

        assert record_write.fs == 360
        assert record_write.fs == record_100_dat.fs
        assert record_write.units == ["mV", "mV"]
        assert record_write.units == record_100_dat.units
        assert record_write.sig_name == ["MLII", "V5"]
        assert record_write.sig_name == record_100_dat.sig_name
        assert record_write.p_signal.size == 1300000
        assert record_write.p_signal.size == record_100_dat.p_signal.size

    @staticmethod
    def _write_csv(path):
        path.write_text("I,II\n0.1,-0.25\n0.5,0.75\n-1.0,0.0\n")
        return str(path)

    def test_extra_csv_fields(self, tmp_path):
        """The first signal must not silently become the row index."""
        csv_file = tmp_path / "rec.csv"
        csv_file.write_text("I,II\n0.1,1.1,2.1\n0.2,1.2,2.2\n")

        with pytest.raises(ValueError, match="more fields than the header"):
            csv_to_wfdb(str(csv_file), fs=100, units="mV", record_only=True)

    def test_record_matches_written_header(self, tmp_path):
        """record_only returns the same fields that are written (#593)."""
        csv_file = self._write_csv(tmp_path / "rec.csv")

        record = csv_to_wfdb(csv_file, fs=100, units="mV", record_only=True)
        csv_to_wfdb(csv_file, fs=100, units="mV", write_dir=str(tmp_path))
        header = rdheader(str(tmp_path / "rec"))

        # Initial values and checksums of the digital samples (gain 200)
        assert record.init_value == [20, -50]
        assert record.checksum == [20 + 100 - 200, 100]
        for field in ["fmt", "adc_gain", "baseline", "adc_res", "adc_zero"]:
            assert getattr(record, field) == getattr(header, field), field
        assert record.init_value == header.init_value
        assert record.checksum == header.checksum

    def test_scalars_broadcast(self, tmp_path):
        """Floats and NumPy scalars are used for all channels (#593)."""
        csv_file = self._write_csv(tmp_path / "rec.csv")

        record = csv_to_wfdb(
            csv_file,
            fs=100,
            units="mV",
            adc_gain=200.5,
            baseline=np.int64(3),
            record_only=True,
        )

        assert record.adc_gain == [200.5, 200.5]
        assert record.baseline == [3, 3]

    def test_zero_and_list_defaults(self, tmp_path):
        """An explicit 0 is kept, and baseline defaults to adc_zero (#593)."""
        csv_file = self._write_csv(tmp_path / "rec.csv")

        record = csv_to_wfdb(
            csv_file, fs=100, units="mV", baseline=0, adc_zero=1024, record_only=True
        )
        assert record.baseline == [0, 0]
        assert record.adc_zero == [1024, 1024]

        record = csv_to_wfdb(
            csv_file, fs=100, units="mV", adc_zero=[1, 2], record_only=True
        )
        assert record.baseline == [1, 2]

    def test_parameters_are_written(self, tmp_path):
        """Header parameters reach the written files (#592)."""
        csv_file = self._write_csv(tmp_path / "rec.csv")

        csv_to_wfdb(
            csv_file,
            fs=100,
            units="mV",
            counter_freq=10,
            base_counter=5,
            dat_file_name="signals.dat",
            skew=[0, 1],
            byte_offset=4,
            adc_res=15,
            adc_zero=[3, 4],
            block_size=0,
            write_dir=str(tmp_path),
        )
        header = rdheader(str(tmp_path / "rec"))

        assert header.counter_freq == 10
        assert header.base_counter == 5
        assert header.file_name == ["signals.dat", "signals.dat"]
        assert header.skew == [0, 1]
        assert header.byte_offset == [4, 4]
        assert header.adc_res == [15, 15]
        assert header.adc_zero == [3, 4]
        assert header.baseline == [3, 4]
        assert (tmp_path / "signals.dat").stat().st_size == 4 + 3 * 2 * 2

    @pytest.mark.parametrize(
        "kwargs",
        [{"checksum": [1, 2]}, {"init_value": 0}, {"samps_per_frame": 2}],
    )
    def test_deprecated_arguments(self, tmp_path, kwargs):
        """Arguments that follow from the samples are ignored with a warning."""
        csv_file = self._write_csv(tmp_path / "rec.csv")

        with pytest.warns(FutureWarning):
            record = csv_to_wfdb(
                csv_file, fs=100, units="mV", record_only=True, **kwargs
            )

        assert record.checksum == [20 + 100 - 200, 100]
        assert record.init_value == [20, -50]
        assert record.samps_per_frame is None

    def test_bool_rejected(self, tmp_path):
        """A bool is not accepted as a numeric header value."""
        csv_file = self._write_csv(tmp_path / "rec.csv")

        with pytest.raises(TypeError, match="adc_gain"):
            csv_to_wfdb(csv_file, fs=100, units="mV", adc_gain=True)

    def test_missing_values(self, tmp_path):
        """Empty CSV fields are written as invalid samples and read back as NaN."""
        csv_file = tmp_path / "rec.csv"
        csv_file.write_text("I,II\n0.1,-0.25\n,0.75\n-1.0,0.0\n")

        csv_to_wfdb(str(csv_file), fs=100, units="mV", write_dir=str(tmp_path))
        record = rdrecord(str(tmp_path / "rec"))

        expected = np.array([[0.1, -0.25], [np.nan, 0.75], [-1.0, 0.0]])
        np.testing.assert_allclose(record.p_signal, expected)
        assert record.init_value == [20, -50]

    def test_no_rows(self, tmp_path):
        """A CSV with a header but no samples gives a clear error."""
        csv_file = tmp_path / "rec.csv"
        csv_file.write_text("I,II\n")

        with pytest.raises(ValueError, match="no samples"):
            csv_to_wfdb(str(csv_file), fs=100, units="mV", write_dir=str(tmp_path))


class TestCsv2Ann:
    """Tests for csv2ann."""

    def test_extra_csv_fields(self, tmp_path):
        """A trailing comma must not turn a numeric event code into an onset."""
        csv_file = tmp_path / "events.csv"
        csv_file.write_text("onset,description\n0.2,001,\n0.7,002,\n")

        with pytest.raises(ValueError, match="more fields than the header"):
            csv2ann(str(csv_file), fs=100, write_dir=str(tmp_path))
        assert not (tmp_path / "events.atr").exists()

    def test_quoted_delimiter(self, tmp_path):
        csv_file = tmp_path / "events.csv"
        csv_file.write_text('onset,description\n0.2,"start, left"\n')

        ann = csv2ann(str(csv_file), fs=100, record_only=True)
        assert ann.sample.tolist() == [20]
        assert ann.aux_note == ["start, left"]

    def test_time_onsets(self, tmp_path):
        """Time onsets are converted to samples and written to write_dir."""
        csv_file = tmp_path / "in" / "example.csv"
        csv_file.parent.mkdir()
        csv_file.write_text("onset,description\n0.2,p-wave\n0.8,qrs\n")
        out_dir = tmp_path / "out"
        out_dir.mkdir()

        csv2ann(str(csv_file), fs=360, write_dir=str(out_dir))

        ann = rdann(str(out_dir / "example"), "atr")
        assert ann.sample.tolist() == [72, 288]
        assert ann.symbol == ['"', '"']
        assert ann.aux_note == ["p-wave", "qrs"]

    @pytest.mark.parametrize("header", [True, False])
    @pytest.mark.parametrize(
        "columns, rows, samples, notes",
        [
            ("onset,description", "0.5,001\n1.0,002\n", [50, 100], ["001", "002"]),
            (
                "onset,duration,description",
                "0.5,,001\n1.0,0.5,002\n",
                [50, 100, 150],
                ["001", "(002", "002)"],
            ),
        ],
    )
    def test_numeric_descriptions(
        self, tmp_path, header, columns, rows, samples, notes
    ):
        """Keep leading zeros in event codes in memory and on disk."""
        csv_file = tmp_path / "events.csv"
        csv_file.write_text((columns + "\n" if header else "") + rows)

        ann = csv2ann(str(csv_file), fs=100, header=header, record_only=True)
        assert ann.aux_note == notes
        assert ann.sample.tolist() == samples

        csv2ann(str(csv_file), fs=100, header=header, write_dir=str(tmp_path))
        saved = wfdb.read_annotations(tmp_path / "events.atr")
        assert saved.aux_note == notes
        assert saved.sample.tolist() == samples

    def test_time_onsets_rounded(self, tmp_path):
        """Time onsets are rounded to the nearest sample, not truncated."""
        csv_file = tmp_path / "example.csv"
        # 0.29 * 100 == 28.999999999999996 in floating point
        csv_file.write_text("onset,description\n0.29,a\n0.57,b\n1.13,c\n")

        ann = csv2ann(str(csv_file), fs=100, record_only=True)

        assert ann.sample.tolist() == [29, 57, 113]

    def test_missing_duration(self, tmp_path):
        """Events with an empty duration are kept, and blank rows are ignored."""
        csv_file = tmp_path / "example.csv"
        csv_file.write_text(
            "onset,duration,description\n0.5,,beat\n1.0,2.0,noise\n,,\n"
        )

        ann = csv2ann(str(csv_file), fs=100, record_only=True)

        assert ann.sample.tolist() == [50, 100, 300]
        assert ann.aux_note == ["beat", "(noise", "noise)"]

    @pytest.mark.parametrize("header", [True, False])
    @pytest.mark.parametrize(
        "row, column",
        [
            ("1,bad,b", "duration"),
            ("bad,1,b", "onset"),
            ("1,inf,b", "duration"),
            ("inf,1,b", "onset"),
        ],
    )
    def test_invalid_time(self, tmp_path, header, row, column):
        """Identify the invalid field without treating a bad duration as blank."""
        csv_file = tmp_path / "events.csv"
        columns = "onset,duration,description\n" if header else ""
        csv_file.write_text(f"{columns}0.5,,a\n{row}\n")

        with pytest.raises(ValueError, match=f"Row 2 .*invalid {column}"):
            csv2ann(str(csv_file), fs=100, header=header, record_only=True)

    @pytest.mark.parametrize(
        "rows, match",
        [
            (
                "onset,duration,description\n0.2,0,a\n0.5,-1,b\n",
                "Row 2 .*negative duration",
            ),
            ("onset,duration,description\n,1.0,a\n1.0,0,b\n", "Row 1 .*no onset"),
            ("onset,duration,description\n0.5,,a\n,,b\n", "Row 2 .*no onset"),
            ("onset,description\n0.5,a\n,b\n", "Row 2 .*no onset"),
            ("onset,description\n0.5,a\n-0.5,b\n", "Row 2 .*negative onset"),
            ("onset,description\n0.8,a\n-0.5,b\n-1.0,c\n", "Row 2 .*negative onset"),
            ("onset,duration,description\n-0.5,1,a\n", "Row 1 .*negative onset"),
        ],
    )
    def test_invalid_rows(self, tmp_path, rows, match):
        """A missing onset, or a negative onset or duration, is an error."""
        csv_file = tmp_path / "example.csv"
        csv_file.write_text(rows)

        with pytest.raises(ValueError, match=match):
            csv2ann(str(csv_file), fs=100, record_only=True)

    @pytest.mark.parametrize(
        "rows, sample, aux_note",
        [
            ("onset,description\n0.5,a\n,\n1.0,\n", [50, 100], ["a", ""]),
            ("onset,description\n0.5,\n1.0,\n", [50, 100], ["", ""]),
            (
                "onset,duration,description\n0.5,0,\n1.0,2,\n",
                [50, 100, 300],
                ["", "(", ")"],
            ),
        ],
    )
    def test_missing_description(self, tmp_path, rows, sample, aux_note):
        """An empty description gives an empty note, and blank rows are ignored."""
        csv_file = tmp_path / "example.csv"
        csv_file.write_text(rows)

        csv2ann(str(csv_file), fs=100, write_dir=str(tmp_path))

        ann = wfdb.read_annotations(tmp_path / "example.atr")
        assert ann.sample.tolist() == sample
        assert ann.aux_note == aux_note

    def test_sample_onsets_no_header(self, tmp_path):
        """Sample onsets are used as-is when time_onset is False."""
        csv_file = tmp_path / "example.csv"
        csv_file.write_text("5,p-wave\n13,qrs\n")

        ann = csv2ann(
            str(csv_file), fs=10, time_onset=False, header=False, record_only=True
        )

        assert ann.sample.tolist() == [5, 13]
        assert ann.aux_note == ["p-wave", "qrs"]

    def test_record_name_with_dots(self, tmp_path, monkeypatch):
        """Dots in the directory or a ./ prefix don't truncate the name (#595)."""
        data_dir = tmp_path / "data" / "v1.2"
        data_dir.mkdir(parents=True)
        (data_dir / "x.csv").write_text("onset,description\n0.5,qrs\n")
        monkeypatch.chdir(data_dir)

        ann = csv2ann("./x.csv", fs=100, record_only=True)
        assert ann.record_name == "x"

        ann = csv2ann(str(data_dir / "x.csv"), fs=100, record_only=True)
        assert ann.record_name == "x"

        out_dir = tmp_path / "out"
        out_dir.mkdir()
        csv2ann(str(data_dir / "x.csv"), fs=100, write_dir=str(out_dir))
        assert (out_dir / "x.atr").exists()

    @staticmethod
    def _assert_two_and_three_col_match(
        two_col, three_col, fs, write_dir, expected_sample, expected_aux
    ):
        expected_symbol = ['"'] * len(expected_sample)

        ann = csv2ann(str(two_col), fs=fs, record_only=True)
        ann_3col = csv2ann(str(three_col), fs=fs, record_only=True)
        assert ann.sample.tolist() == expected_sample
        assert ann.symbol == expected_symbol
        assert ann.aux_note == expected_aux
        assert ann.sample.tolist() == ann_3col.sample.tolist()
        assert ann.symbol == ann_3col.symbol
        assert ann.aux_note == ann_3col.aux_note

        csv2ann(str(two_col), fs=fs, write_dir=str(write_dir))
        csv2ann(str(three_col), fs=fs, write_dir=str(write_dir))
        written = wfdb.read_annotations(write_dir / f"{two_col.stem}.atr")
        written_3col = wfdb.read_annotations(write_dir / f"{three_col.stem}.atr")
        assert written.sample.tolist() == expected_sample
        assert written.symbol == expected_symbol
        assert written.aux_note == expected_aux
        assert written.sample.tolist() == written_3col.sample.tolist()
        assert written.symbol == written_3col.symbol
        assert written.aux_note == written_3col.aux_note

    def test_unsorted_two_column_time_onsets(self, tmp_path):
        """Unsorted two-column time onsets sort stably and match three columns."""
        two_col = tmp_path / "two_col.csv"
        two_col.write_text(
            "onset,description\n"
            "1.0,late1\n"
            "0.2,early1\n"
            ",\n"
            "1.0,late2\n"
            "0.5,mid\n"
            "0.2,early2\n"
        )
        three_col = tmp_path / "three_col.csv"
        three_col.write_text(
            "onset,duration,description\n"
            "1.0,0,late1\n"
            "0.2,0,early1\n"
            ",,\n"
            "1.0,0,late2\n"
            "0.5,0,mid\n"
            "0.2,0,early2\n"
        )

        self._assert_two_and_three_col_match(
            two_col,
            three_col,
            100,
            tmp_path,
            [20, 20, 50, 100, 100],
            ["early1", "early2", "mid", "late1", "late2"],
        )

    @pytest.mark.parametrize("header", [True, False])
    def test_unsorted_two_column_sample_onsets(self, tmp_path, header):
        """Unsorted two-column sample onsets sort stably with or without header."""
        rows = "100,late1\n20,early1\n100,late2\n50,mid\n20,early2\n"
        if header:
            rows = "onset,description\n" + rows
        csv_file = tmp_path / "samples.csv"
        csv_file.write_text(rows)

        expected_sample = [20, 20, 50, 100, 100]
        expected_symbol = ['"'] * 5
        expected_aux = ["early1", "early2", "mid", "late1", "late2"]

        ann = csv2ann(str(csv_file), time_onset=False, header=header, record_only=True)
        assert ann.sample.tolist() == expected_sample
        assert ann.symbol == expected_symbol
        assert ann.aux_note == expected_aux

        csv2ann(
            str(csv_file),
            time_onset=False,
            header=header,
            write_dir=str(tmp_path),
        )
        written = wfdb.read_annotations(tmp_path / "samples.atr")
        assert written.sample.tolist() == expected_sample
        assert written.symbol == expected_symbol
        assert written.aux_note == expected_aux

    def test_unsorted_two_column_equal_onset_stability(self, tmp_path):
        """Equal two-column onsets preserve their original CSV row order."""
        # 30 equal onsets catch an unstable sort such as quicksort.
        labels = [f"event_{i:02d}" for i in range(30)]
        tied_csv = tmp_path / "tied.csv"
        tied_csv.write_text(
            "onset,description\n" + "".join(f"1.0,{label}\n" for label in labels)
        )

        tied_ann = csv2ann(str(tied_csv), fs=100, record_only=True)
        assert tied_ann.sample.tolist() == [100] * 30
        assert tied_ann.symbol == ['"'] * 30
        assert tied_ann.aux_note == labels

        csv2ann(str(tied_csv), fs=100, write_dir=str(tmp_path))
        tied_written = wfdb.read_annotations(tmp_path / "tied.atr")
        assert tied_written.sample.tolist() == [100] * 30
        assert tied_written.symbol == ['"'] * 30
        assert tied_written.aux_note == labels

    @pytest.mark.parametrize(
        "fs, rows, expected_sample, expected_aux",
        [
            pytest.param(
                10,
                [
                    ("1.002", "t1002"),
                    ("1.001", "t1001_first"),
                    ("1.001", "t1001_second"),
                ],
                [10, 10, 10],
                ["t1001_first", "t1001_second", "t1002"],
                id="tie_fs10",
            ),
            pytest.param(
                1,
                [("1.001", "later"), ("0.999", "earlier")],
                [1, 1],
                ["earlier", "later"],
                id="tie_fs1",
            ),
        ],
    )
    def test_unsorted_two_column_rounding_ties(
        self, tmp_path, fs, rows, expected_sample, expected_aux
    ):
        """Onsets that round to the same sample follow sorted onset order."""
        two_col = tmp_path / "two_col.csv"
        two_col.write_text(
            "onset,description\n" + "".join(f"{onset},{desc}\n" for onset, desc in rows)
        )
        three_col = tmp_path / "three_col.csv"
        three_col.write_text(
            "onset,duration,description\n"
            + "".join(f"{onset},0,{desc}\n" for onset, desc in rows)
        )

        self._assert_two_and_three_col_match(
            two_col, three_col, fs, tmp_path, expected_sample, expected_aux
        )

    @pytest.mark.parametrize(
        "rows, time_onset, expected_sample, expected_aux_note",
        [
            ("onset,description\n", True, [], []),
            ("onset,description\n", False, [], []),
            ("onset,description\n0.5,only\n", True, [50], ["only"]),
            ("onset,description\n50,only\n", False, [50], ["only"]),
        ],
    )
    def test_two_column_empty_and_single_event(
        self, tmp_path, rows, time_onset, expected_sample, expected_aux_note
    ):
        """Zero-event and single-event two-column CSV files convert without error."""
        csv_file = tmp_path / "edge.csv"
        csv_file.write_text(rows)
        fs = 100 if time_onset else None

        ann = csv2ann(str(csv_file), fs=fs, time_onset=time_onset, record_only=True)
        assert ann.sample.tolist() == expected_sample
        assert ann.symbol == ['"'] * len(expected_sample)
        assert ann.aux_note == expected_aux_note

        csv2ann(str(csv_file), fs=fs, time_onset=time_onset, write_dir=str(tmp_path))
        written = wfdb.read_annotations(tmp_path / "edge.atr")
        assert written.sample.tolist() == expected_sample
        assert written.symbol == ['"'] * len(expected_sample)
        assert written.aux_note == expected_aux_note


class TestWfdbToWav:
    """Tests for wfdb_to_wav."""

    # 11-bit samples, a signal with two samples per frame, and 8-bit samples
    @pytest.mark.parametrize("record_name", ["100", "test01_00s_frame", "3000003_0003"])
    def test_samples(self, tmp_path, record_name):
        """One 16-bit sample per frame is written for each signal (#410)."""
        wav_file = str(tmp_path / "out.wav")
        wfdb_to_wav(f"sample-data/{record_name}", output_filename=wav_file)

        # Samples are offset by the ADC zero and shifted to fill 16 bits
        record = wfdb.read_record(
            f"sample-data/{record_name}", layout="uniform", kind="digital"
        )
        metadata = record.metadata
        shift = np.array([16 - ch.storage.adc_res for ch in metadata.channels])
        adc_zero = [ch.storage.adc_zero for ch in metadata.channels]
        expected = (record.signals.values - adc_zero) << shift

        with wave.open(wav_file, "rb") as wav:
            assert wav.getnchannels() == metadata.n_signals
            assert wav.getsampwidth() == 2
            assert wav.getframerate() == metadata.fs
            assert wav.getnframes() == metadata.n_frames
            frames = wav.readframes(metadata.n_frames)
        samples = np.frombuffer(frames, dtype="<i2").reshape(expected.shape)
        np.testing.assert_array_equal(samples, expected)

    @pytest.mark.parametrize("record_name", ["100", "test01_00s_frame", "3000003_0003"])
    def test_write_header(self, tmp_path, monkeypatch, record_name):
        """The header written with write_header=True describes the .wav file."""
        record_path = os.path.abspath(f"sample-data/{record_name}")
        monkeypatch.chdir(tmp_path)
        wfdb_to_wav(record_path, write_header=True)

        # Read back as one sample per frame, with the same physical values
        record = wfdb.read_record(record_name, layout="uniform")
        expected = wfdb.read_record(record_path, layout="uniform")
        channels = record.metadata.channels
        assert len(channels) == expected.metadata.n_signals
        assert all(ch.storage.samples_per_frame == 1 for ch in channels)
        np.testing.assert_array_equal(record.signals.values, expected.signals.values)
        digital = wfdb.read_record(record_name, layout="uniform", kind="digital")
        checksums = digital.signals.values.sum(axis=0) % 65536
        assert [ch.storage.checksum % 65536 for ch in channels] == checksums.tolist()

    @staticmethod
    def read_wav(wav_file, n_sig):
        """Read the samples of a .wav file as an array with one column per signal."""
        with wave.open(wav_file, "rb") as wav:
            assert wav.getnchannels() == n_sig
            frames = wav.readframes(wav.getnframes())
        return np.frombuffer(frames, dtype="<i2").reshape((-1, n_sig))

    @staticmethod
    def expected_samples(record):
        """Shift the digital samples of a record to fill 16 bits."""
        shift = np.array([16 - res for res in record.adc_res])
        return (record.d_signal - record.adc_zero) << shift

    def test_sampfrom_sampto(self, tmp_path, monkeypatch):
        """Only the samples from sampfrom to sampto are written."""
        record_path = os.path.abspath("sample-data/100")
        monkeypatch.chdir(tmp_path)
        wfdb_to_wav(record_path, sampfrom=100, sampto=600, write_header=True)

        record = rdrecord(record_path, sampfrom=100, sampto=600, physical=False)
        expected = self.expected_samples(record)
        np.testing.assert_array_equal(self.read_wav("100.wav", 2), expected)
        assert rdheader("100").init_value == expected[0].tolist()

    @pytest.mark.parametrize("location", ["relative", "subdirectory", "absolute"])
    def test_write_header_custom_output(self, tmp_path, monkeypatch, location):
        """With a custom output name, the header accompanies that .wav file."""
        record_path = os.path.abspath("sample-data/100")
        work = tmp_path / "work"
        work.mkdir()
        monkeypatch.chdir(work)
        # Existing files named after the input record must not be overwritten
        (work / "100.hea").write_text("existing header")

        if location == "relative":
            directory = work
            output = "excerpt-1.wav"
        elif location == "subdirectory":
            directory = work / "out"
            directory.mkdir()
            output = os.path.join("out", "excerpt-1.wav")
        else:
            directory = tmp_path / "absolute"
            directory.mkdir()
            output = str(directory / "excerpt-1.wav")

        wfdb_to_wav(
            record_path,
            sampfrom=100,
            sampto=600,
            output_filename=output,
            write_header=True,
        )

        header = (directory / "excerpt-1.hea").read_text().splitlines()
        assert header[0].split()[0] == "excerpt-1"
        assert [line.split()[0] for line in header[1:3]] == [
            "excerpt-1.wav",
            "excerpt-1.wav",
        ]
        record = wfdb.read_record(directory / "excerpt-1", layout="uniform")
        expected = wfdb.read_record(record_path, start=100, stop=600, layout="uniform")
        np.testing.assert_array_equal(record.signals.values, expected.signals.values)
        assert (work / "100.hea").read_text() == "existing header"

    @pytest.mark.parametrize("name", ["my excerpt.wav", "a.b.wav", ".wav", "-a.wav"])
    def test_write_header_invalid_record_name(self, tmp_path, monkeypatch, name):
        """A name that can't be a record name fails before writing anything."""
        record_path = os.path.abspath("sample-data/100")
        monkeypatch.chdir(tmp_path)
        with pytest.raises(ValueError, match="record name"):
            wfdb_to_wav(
                record_path, sampto=100, output_filename=name, write_header=True
            )
        assert list(tmp_path.iterdir()) == []

        # Without a header, the name is only a file name
        wfdb_to_wav(record_path, sampto=100, output_filename=name)
        assert [p.name for p in tmp_path.iterdir()] == [name]

    def test_write_header_multiple_excerpts(self, tmp_path, monkeypatch):
        """Each custom output keeps its own header."""
        record_path = os.path.abspath("sample-data/100")
        monkeypatch.chdir(tmp_path)
        excerpts = {"first": (0, 100), "second": (200, 350)}
        for name, (start, stop) in excerpts.items():
            wfdb_to_wav(
                record_path,
                sampfrom=start,
                sampto=stop,
                output_filename=f"{name}.wav",
                write_header=True,
            )

        assert sorted(p.name for p in tmp_path.iterdir()) == [
            "first.hea",
            "first.wav",
            "second.hea",
            "second.wav",
        ]
        for name, (start, stop) in excerpts.items():
            record = wfdb.read_record(name, layout="uniform")
            expected = wfdb.read_record(
                record_path, start=start, stop=stop, layout="uniform"
            )
            np.testing.assert_array_equal(
                record.signals.values, expected.signals.values
            )

    def test_write_header_skew(self, tmp_path, monkeypatch):
        """The header does not repeat a skew already applied to the samples."""
        record_path = os.path.abspath("sample-data/100skew")
        monkeypatch.chdir(tmp_path)
        wfdb_to_wav(record_path, sampto=1000, write_header=True)

        expected = rdrecord(record_path, sampto=1000)
        record = rdrecord("100skew")
        assert not any(record.skew)
        np.testing.assert_array_equal(record.p_signal, expected.p_signal)

    def test_fractional_sampling_frequency(self, tmp_path, monkeypatch):
        """A fractional sampling frequency is rounded in the .wav file only.

        WFDB's ``mit2wav`` writes 16 Hz for drive02 (15.5 Hz), and its header
        keeps 15.5 Hz.
        """
        record_path = os.path.abspath("sample-data/drive02")
        monkeypatch.chdir(tmp_path)
        wfdb_to_wav(record_path, sampto=1000, write_header=True)

        with wave.open("drive02.wav", "rb") as wav:
            assert wav.getframerate() == 16
        record = wfdb.read_record("drive02", layout="uniform")
        expected = wfdb.read_record(record_path, layout="uniform", stop=1000)
        assert record.metadata.fs == 15.5
        np.testing.assert_array_equal(record.signals.values, expected.signals.values)

    def test_sampling_frequency_below_half_hz(self, tmp_path, monkeypatch):
        """A sampling frequency that rounds to 0 Hz cannot be written."""
        monkeypatch.chdir(tmp_path)
        (tmp_path / "slow.hea").write_text(
            "slow 1 0.4 2\nslow.dat 16 200 16 0 0 0 0 x\n"
        )
        (tmp_path / "slow.dat").write_bytes(struct.pack("<hh", 1, 2))
        with pytest.raises(ValueError, match="rounds to 0 Hz"):
            wfdb_to_wav("slow")

    @pytest.mark.parametrize(
        ("signal_line", "dtype", "shift"),
        [
            ("16", "<i2", 0),
            ("16 200", "<i2", 0),
            ("16 200 0", "<i2", 0),
            ("16 200 0 0", "<i2", 0),
            ("16 200 12", "<i2", 4),
            ("32 200", "<i4", 0),
            ("32 200 24 0", "<i4", 0),
        ],
    )
    def test_adc_fields_omitted(self, tmp_path, monkeypatch, signal_line, dtype, shift):
        """An unknown ADC resolution is taken from the signal format."""
        monkeypatch.chdir(tmp_path)
        sig = np.arange(-50, 50).reshape(-1, 1) * 3
        (tmp_path / "short.hea").write_text(
            f"short 1 100 100\nshort.dat {signal_line}\n"
        )
        (tmp_path / "short.dat").write_bytes(sig.astype(dtype).tobytes())
        wfdb_to_wav("short", write_header=True)

        np.testing.assert_array_equal(self.read_wav("short.wav", 1), sig << shift)
        np.testing.assert_allclose(rdrecord("short").p_signal, sig / 200)

    def test_rejects_samples_beyond_16_bits(self, tmp_path, monkeypatch):
        """Values that do not fit raise an error instead of wrapping."""
        monkeypatch.chdir(tmp_path)
        (tmp_path / "wide.hea").write_text("wide 1 100 2\nwide.dat 32 200\n")
        (tmp_path / "wide.dat").write_bytes(struct.pack("<ii", 0, 50000))
        with pytest.raises(ValueError, match="do not fit in the 16 bits"):
            wfdb_to_wav("wide")
        assert not (tmp_path / "wide.wav").exists()

    def test_channels(self, tmp_path):
        """Only the selected channels are written."""
        wav_file = str(tmp_path / "out.wav")
        wfdb_to_wav("sample-data/100", channels=[1], output_filename=wav_file)

        record = rdrecord("sample-data/100", channels=[1], physical=False)
        expected = self.expected_samples(record)
        np.testing.assert_array_equal(self.read_wav(wav_file, 1), expected)

    @pytest.mark.parametrize("adc_res", [11, 12])
    def test_invalid_samples(self, tmp_path, monkeypatch, adc_res):
        """Invalid samples are written as -32768, the format 16 invalid value."""
        monkeypatch.chdir(tmp_path)
        d_signal = np.array([[100], [-2048], [-200]])
        wrsamp(
            "invalid",
            fs=100,
            units=["mV"],
            sig_name=["x"],
            d_signal=d_signal,
            fmt=["212"],
            adc_gain=[200],
            baseline=[0],
        )
        header = rdheader("invalid")
        header.adc_res = [adc_res]
        header.wrheader()

        # Write the .wav file and its header in a separate directory
        record_path = str(tmp_path / "invalid")
        (tmp_path / "out").mkdir()
        monkeypatch.chdir(tmp_path / "out")
        wfdb_to_wav(record_path, write_header=True)

        # -2048 is the format 212 invalid value
        shift = 16 - adc_res
        expected = [[100 << shift], [-32768], [-200 << shift]]
        np.testing.assert_array_equal(self.read_wav("invalid.wav", 1), expected)

        # Read back as missing
        record = rdrecord("invalid")
        expected = rdrecord(record_path)
        np.testing.assert_array_equal(record.p_signal, expected.p_signal)
        assert np.isnan(record.p_signal[1, 0])


class TestReadWav:
    """Tests for read_wav."""

    @pytest.mark.parametrize(
        ("sample_width", "frames", "expected"),
        [
            (
                2,
                np.array([[1000, -1000], [32767, -32767], [1, 31]], dtype="<i2"),
                [[1000, -1000], [32767, -32767], [1, 31]],
            ),
            (
                1,
                np.array([[0, 128], [255, 10], [200, 129]], dtype="u1"),
                [[-128, 0], [127, -118], [72, 1]],
            ),
        ],
    )
    def test_samples(self, tmp_path, monkeypatch, sample_width, frames, expected):
        """The samples are returned as stored, like wav2mit reads them."""
        monkeypatch.chdir(tmp_path)
        with wave.open("in.wav", "wb") as wav:
            wav.setnchannels(2)
            wav.setsampwidth(sample_width)
            wav.setframerate(100)
            wav.writeframes(frames.tobytes())

        record = read_wav("in.wav", delete_file=False, record_only=True)
        assert record.sig_len == 3
        assert record.fs == 100
        np.testing.assert_array_equal(record.d_signal, expected)

        # The same samples as a header for the .wav file gives, like wav2mit writes
        fmt = "16" if sample_width == 2 else "80"
        Path("in.hea").write_text(f"in 2 100 3\nin.wav {fmt}+44\nin.wav {fmt}+44\n")
        header_read = wfdb.read_record("in", layout="uniform", kind="digital")
        np.testing.assert_array_equal(header_read.signals.values, expected)

    def test_wfdb_to_wav(self, tmp_path):
        """The samples written by wfdb_to_wav are read back unchanged."""
        wav_file = str(tmp_path / "out.wav")
        wfdb_to_wav("sample-data/100", sampto=1000, output_filename=wav_file)

        record = read_wav(wav_file, delete_file=False, record_only=True)
        expected = TestWfdbToWav.expected_samples(
            rdrecord("sample-data/100", sampto=1000, physical=False)
        )
        np.testing.assert_array_equal(record.d_signal, expected)


class TestWfdbToMat:
    """Tests for the io.convert.matlab module."""

    SAMPLE_DATA = Path(__file__).resolve().parents[2] / "sample-data"

    def test_basic_roundtrip_and_padding(self, tmp_path, monkeypatch):
        """16-bit MAT-file output pads to 8-byte boundary and round-trips cleanly."""
        monkeypatch.chdir(tmp_path)
        src = str(self.SAMPLE_DATA / "100")

        # 2 channels * 5 samples * 2 bytes = 20 bytes (requires 4 bytes padding)
        wfdb_to_mat(src, sampto=5)

        mat_path = tmp_path / "100m.mat"
        assert mat_path.stat().st_size == 192 + 24

        mat_val = loadmat(mat_path)["val"]
        orig_d = rdrecord(src, sampto=5, physical=False)
        orig_p = rdrecord(src, sampto=5)
        expected_val = (orig_d.d_signal - np.asarray(orig_d.adc_zero)).T
        assert mat_val.dtype == np.int16
        np.testing.assert_array_equal(mat_val, expected_val)

        reloaded = rdrecord(str(tmp_path / "100m"))
        reloaded_d = rdrecord(str(tmp_path / "100m"), physical=False)
        np.testing.assert_allclose(reloaded.p_signal, orig_p.p_signal)
        assert reloaded.checksum == reloaded_d.calc_checksum()

    def test_channels_and_sampfrom_slice(self, tmp_path, monkeypatch):
        """channels selection and sampfrom without sampto produce valid output."""
        monkeypatch.chdir(tmp_path)
        sig = np.arange(40, dtype=np.int16).reshape(20, 2)
        wrsamp(
            "tiny",
            fs=100,
            units=["mV", "mV"],
            sig_name=["I", "II"],
            d_signal=sig,
            fmt=["16", "16"],
            adc_gain=[100, 200],
            baseline=[0, 0],
            write_dir=str(tmp_path),
        )

        # sampfrom > sig_len / 2 used to make desired_length negative
        wfdb_to_mat(str(tmp_path / "tiny"), sampfrom=12, channels=[1])

        mat_val = loadmat(tmp_path / "tinym.mat")["val"]
        assert mat_val.shape == (1, 8)
        np.testing.assert_array_equal(mat_val[0], sig[12:, 1])

        reloaded = rdrecord(str(tmp_path / "tinym"))
        orig = rdrecord(str(tmp_path / "tiny"), sampfrom=12, channels=[1])
        assert reloaded.n_sig == 1
        assert reloaded.sig_name == ["II"]
        np.testing.assert_allclose(reloaded.p_signal, orig.p_signal)

    def test_format_80_uint8(self, tmp_path, monkeypatch):
        """8-bit (format 80) records write offset-binary uint8 MAT-files."""
        monkeypatch.chdir(tmp_path)
        src = str(self.SAMPLE_DATA / "binformats")

        wfdb_to_mat(src, sampto=10, channels=[3])

        mat_val = loadmat(tmp_path / "binformatsm.mat")["val"]
        orig_d = rdrecord(src, sampto=10, channels=[3], physical=False)
        orig_p = rdrecord(src, sampto=10, channels=[3])
        assert mat_val.dtype == np.uint8
        np.testing.assert_array_equal(mat_val, (orig_d.d_signal + 128).T)

        reloaded = rdrecord(str(tmp_path / "binformatsm"))
        reloaded_d = rdrecord(str(tmp_path / "binformatsm"), physical=False)
        assert reloaded.fmt == ["80"]
        np.testing.assert_allclose(reloaded.p_signal, orig_p.p_signal)
        assert reloaded.checksum == reloaded_d.calc_checksum()

    def test_format_32_int32_and_missing_adc_fields(self, tmp_path, monkeypatch):
        """24/32-bit records and headers with unset adc_res/adc_zero write int32."""
        monkeypatch.chdir(tmp_path)
        src = str(self.SAMPLE_DATA / "n8_evoked_raw_95_F1_R9")

        wfdb_to_mat(src, sampto=10)

        mat_val = loadmat(tmp_path / "n8_evoked_raw_95_F1_R9m.mat")["val"]
        orig_d = rdrecord(src, sampto=10, physical=False)
        orig_p = rdrecord(src, sampto=10)
        assert mat_val.dtype == np.int32
        np.testing.assert_array_equal(mat_val, orig_d.d_signal.T)

        reloaded = rdrecord(str(tmp_path / "n8_evoked_raw_95_F1_R9m"))
        reloaded_d = rdrecord(str(tmp_path / "n8_evoked_raw_95_F1_R9m"), physical=False)
        assert reloaded.fmt == ["32", "32"]
        np.testing.assert_allclose(reloaded.p_signal, orig_p.p_signal)
        assert reloaded.checksum == reloaded_d.calc_checksum()

    @pytest.mark.parametrize("adc_zero", [-1, 1])
    def test_shifted_samples_promote_to_int32(self, tmp_path, monkeypatch, adc_zero):
        """Do not wrap a valid shifted sample to the missing value."""
        monkeypatch.chdir(tmp_path)
        samples = np.array([[-32768], [-32767], [0], [32767]], dtype=np.int16)
        Record(
            record_name="shifted",
            n_sig=1,
            sig_len=len(samples),
            fs=100,
            units=["mV"],
            sig_name=["I"],
            d_signal=samples,
            file_name=["shifted.dat"],
            fmt=["16"],
            adc_gain=[200],
            baseline=[0],
            adc_res=[16],
            adc_zero=[adc_zero],
            block_size=[0],
            init_value=[int(samples[0, 0])],
            checksum=[int(samples.sum() % 65536)],
        ).wrsamp()

        wfdb_to_mat("shifted")

        mat_val = loadmat("shiftedm.mat")["val"]
        assert mat_val.dtype == np.int32
        expected = samples[:, 0].astype(np.int64) - adc_zero
        expected[0] = -2147483648
        np.testing.assert_array_equal(mat_val[0], expected)
        output = rdrecord("shiftedm", physical=False)
        np.testing.assert_array_equal(output.d_signal[:, 0], expected)

    def test_adc_res_understates_sample_range(self, tmp_path, monkeypatch):
        """Choose the MAT type from actual samples as well as adc_res."""
        monkeypatch.chdir(tmp_path)
        samples = np.array([[100], [300], [-300]], dtype=np.int16)
        Record(
            record_name="understated",
            n_sig=1,
            sig_len=len(samples),
            fs=100,
            units=["mV"],
            sig_name=["I"],
            d_signal=samples,
            file_name=["understated.dat"],
            fmt=["16"],
            adc_gain=[200],
            baseline=[0],
            adc_res=[8],
            adc_zero=[0],
            block_size=[0],
            init_value=[int(samples[0, 0])],
            checksum=[int(samples.sum() % 65536)],
        ).wrsamp()

        wfdb_to_mat("understated")

        mat_val = loadmat("understatedm.mat")["val"]
        assert mat_val.dtype == np.int16
        np.testing.assert_array_equal(mat_val[0], samples[:, 0])

    def test_shifted_samples_exceed_int32(self, tmp_path, monkeypatch):
        """Fail before writing when no supported type preserves valid samples."""
        monkeypatch.chdir(tmp_path)
        Record(
            record_name="too_large",
            n_sig=1,
            sig_len=1,
            fs=100,
            units=["mV"],
            sig_name=["I"],
            d_signal=np.array([[2147483647]], dtype=np.int32),
            file_name=["too_large.dat"],
            fmt=["32"],
            adc_gain=[200],
            baseline=[0],
            adc_res=[32],
            adc_zero=[-1],
            block_size=[0],
            init_value=[2147483647],
            checksum=[65535],
        ).wrsamp()

        with pytest.raises(ValueError, match="Shifted samples exceed"):
            wfdb_to_mat("too_large")
        assert not (tmp_path / "too_largem.mat").exists()

    def test_missing_samples_preserved(self, tmp_path, monkeypatch):
        """Missing samples are preserved without overflow."""
        monkeypatch.chdir(tmp_path)

        # Missing samples with non-zero adc_zero (format 516)
        mixed_src = str(self.SAMPLE_DATA / "mixedsignals")
        wfdb_to_mat(mixed_src, sampto=20)
        mixed_orig = rdrecord(mixed_src, sampto=20)
        mixed_reloaded = rdrecord(str(tmp_path / "mixedsignalsm"))
        np.testing.assert_allclose(
            mixed_reloaded.p_signal, mixed_orig.p_signal, equal_nan=True
        )

    def test_skew_not_applied_twice(self, tmp_path, monkeypatch):
        """Skewed record should not be skewed a second time when read back."""
        monkeypatch.chdir(tmp_path)

        skew_src = str(self.SAMPLE_DATA / "100skew")
        wfdb_to_mat(skew_src, sampto=20)
        skew_orig = rdrecord(skew_src, sampto=20)
        skew_reloaded = rdrecord(str(tmp_path / "100skewm"))
        np.testing.assert_allclose(skew_reloaded.p_signal, skew_orig.p_signal)

    def test_forward_slash_path(self, tmp_path, monkeypatch):
        """Forward-slash record paths work cross-platform and write into cwd."""
        monkeypatch.chdir(tmp_path)
        # The bug this guards against only appeared on Windows; on other
        # platforms this checks that the basename is still used.
        src = (self.SAMPLE_DATA / "100").as_posix()

        wfdb_to_mat(src, sampto=8)

        assert (tmp_path / "100m.mat").exists()
        assert (tmp_path / "100m.hea").exists()
