import os
import posixpath
import struct

import numpy as np

from wfdb.io import Record, _header, download
from wfdb.io._coreio import (
    _check_source_pn_dir,
    _open_input_file,
    _split_path,
    warn_deprecated_pn_dir,
)
from wfdb.io._signal import BIT_RES, _checksums, _digi_nan
from wfdb.io.record import rdrecord


@warn_deprecated_pn_dir
def wfdb_to_wav(
    record_name,
    pn_dir=None,
    sampfrom=0,
    sampto=None,
    channels=None,
    output_filename="",
    write_header=False,
):
    """Convert a WFDB record to .wav format.

    The .wav file has format 16, multiplexed signals, and embedded header information.

    A .wav file stores its sampling frequency as a whole number of Hz. As in
    WFDB's ``mit2wav``, a fractional sampling frequency is rounded to the
    nearest whole number, with halves rounded up, in the .wav file. The header
    written with `write_header` keeps the exact sampling frequency.

    Parameters
    ----------
    record_name : str
        The name of the input WFDB record to be read. Can also work with both
        EDF and WAV files.
    pn_dir : str, optional
        Option used to stream data from Physionet. The Physionet
        database directory from which to find the required record files.
        eg. For record '100' in 'http://physionet.org/content/mitdb'
        pn_dir='mitdb'.
    sampfrom : int, optional
        The starting sample number to read for all channels.
    sampto : int, 'end', optional
        The sample number at which to stop reading for all channels.
        Reads the entire duration by default.
    channels : list, optional
        List of integer indices specifying the channels to be read.
        Reads all channels by default.
    output_filename : str, optional
        The desired name of the output file. If this value set to the
        default value of '', then the output filename will be 'REC.wav'.
    write_header : bool, optional
        Whether to write (True) or not to write (False) a header file to
        accompany the generated WAV file. The default value is 'False'. The
        header is written next to the WAV file, with the same name before
        '.wav', so with a custom `output_filename` that name must be a valid
        record name.

    Returns
    -------
    N/A

    Examples
    --------
    >>> from wfdb.io.convert import wfdb_to_wav
    >>> wfdb_to_wav('100', pn_dir='mitdb', sampto=1000)

    The output file name is '100.wav'

    """
    record = rdrecord(
        record_name,
        pn_dir=pn_dir,
        sampfrom=sampfrom,
        sampto=sampto,
        channels=channels,
        physical=False,
        smooth_frames=True,
    )
    record_name_out = _split_path(record_name)[1].replace("-", "_")

    # Get information needed for the header and format chunks
    num_samps = record.sig_len
    # A .wav file can only store a whole number of samples per second.
    # Halves round up, as in the WFDB library.
    samps_per_second = int(np.floor(record.fs + 0.5))
    if samps_per_second < 1:
        raise ValueError(
            f"The sampling frequency {record.fs} Hz rounds to 0 Hz, "
            "which a .wav file cannot store"
        )
    frame_length = record.n_sig * 2
    chunk_bytes = num_samps * frame_length
    file_bytes = chunk_bytes + 36
    # An ADC resolution that is omitted or 0 is unknown, so use the resolution of
    # the signal format. Resolutions above 16 bits leave the samples unshifted.
    adc_res = [
        min(res or BIT_RES[fmt], 16) for res, fmt in zip(record.adc_res, record.fmt)
    ]
    # Each sample is written as 16 bits, but readers expect one byte per sample
    # if the header declares 8 bits or fewer
    bits_per_sample = max(adc_res) if max(adc_res) > 8 else 16
    offset = [zero or 0 for zero in record.adc_zero]
    shift = [(16 - v) for v in adc_res]

    # Offset the samples by the ADC zero and shift them to fill 16 bits.
    # Invalid samples are written as the format 16 invalid value, since
    # shifting them could overflow.
    samples = np.left_shift(record.d_signal.astype(np.int64) - offset, shift)
    for ch, fmt in enumerate(record.fmt):
        invalid = _digi_nan(fmt)
        if invalid is not None:
            samples[record.d_signal[:, ch] == invalid, ch] = _digi_nan("16")
    # Casting would wrap larger values silently
    if samples.size and (np.min(samples) < -32768 or np.max(samples) > 32767):
        raise ValueError(
            f"The samples of record {record_name} do not fit in the 16 bits "
            "that wfdb_to_wav writes"
        )
    sig_data = samples.astype(np.int16).reshape((1, -1))

    # Start writing the file
    custom_output = output_filename != ""
    if custom_output:
        if not output_filename.endswith(".wav"):
            raise Exception("Name of output file must end in '.wav'")
        # Check the header's record name before writing anything
        header_name = os.path.basename(output_filename)[: -len(".wav")]
        if write_header and _header._RECORD_NAME.fullmatch(header_name) is None:
            raise ValueError(
                "With write_header, the name of the output file before '.wav' "
                f"is the record name, so it {_header._RECORD_NAME_RULE}"
            )
    else:
        output_filename = record_name_out + ".wav"

    with open(output_filename, "wb") as f:
        # Write the WAV file identifier
        f.write(struct.pack(">4s", b"RIFF"))
        # Write the number of bytes to follow in the file (num_samps*frame_length)
        # sample bytes, and 36 more bytes of miscellaneous embedded header
        f.write(struct.pack("<I", file_bytes))
        # Descriptor for the format of the file
        f.write(struct.pack(">8s", b"WAVEfmt "))
        # Number of bytes to follow in the format chunk
        f.write(struct.pack("<I", 16))
        # The format tag
        f.write(struct.pack("<H", 1))
        # The number of signals
        f.write(struct.pack("<H", record.n_sig))
        # The samples per second
        f.write(struct.pack("<I", samps_per_second))
        # The number of bytes per second
        f.write(struct.pack("<I", samps_per_second * frame_length))
        # The length of each frame
        f.write(struct.pack("<H", frame_length))
        # The number of bits per samples
        f.write(struct.pack("<H", bits_per_sample))
        # The descriptor to indicate that the data information is next
        f.write(struct.pack(">4s", b"data"))
        # The number of bytes in the signal data chunk
        f.write(struct.pack("<I", chunk_bytes))
        # Write the multiplexed signal data
        sig_data.tofile(f)

    # If asked to write the accompanying header file
    if write_header:
        record.adc_zero = record.n_sig * [0]
        record.adc_res = record.n_sig * [16]
        record.adc_gain = [(r * (1 << shift[i])) for i, r in enumerate(record.adc_gain)]
        record.baseline = [(b - offset[i]) for i, b in enumerate(record.baseline)]
        record.baseline = [(b * (1 << shift[i])) for i, b in enumerate(record.baseline)]
        write_dir = ""
        wav_name = record_name_out + ".wav"
        if custom_output:
            # The header accompanies the WAV file that the caller named
            write_dir, wav_name = os.path.split(output_filename)
            record.record_name = wav_name[: -len(".wav")]
        record.file_name = record.n_sig * [wav_name]
        record.block_size = record.n_sig * [0]
        record.fmt = record.n_sig * ["16"]
        record.samps_per_frame = record.n_sig * [1]
        # The samples written are already aligned
        record.skew = None
        record.init_value = sig_data[0][: record.n_sig].tolist()
        record.checksum = _checksums(sig_data.reshape((-1, record.n_sig)))
        record.byte_offset = record.n_sig * [44]
        # Write the header file
        record.wrheader(write_dir=write_dir)


@warn_deprecated_pn_dir
def read_wav(record_name, pn_dir=None, delete_file=True, record_only=False):
    """Convert a .wav file to WFDB format.

    The .wav file has format 16, multiplexed signals, and embedded header information.
    See here for more details about the formatting of a .wav file:
    http://soundfile.sapp.org/doc/WaveFormat/.

    This process may not work with some .wav files that are encoded using
    variants of the original .wav format that are not WFDB-compatible. In
    principle, this program should be able to recognize such files by their
    format codes, and it will produce an error message in such cases. If
    the format code is incorrect, however, `read_wav` may not recognize that
    an error has occurred.

    Parameters
    ----------
    record_name : str
        The path of the input .wav file to be read, including its
        extension. This can also be a cloud URI, such as
        'physionet://<database>/<version>/<file>.wav' or 's3://...', which
        is read without saving a copy of the file.
    pn_dir : str, optional
        Option used to stream data from Physionet. The Physionet
        database directory from which to find the required record files.
        eg. For record '100' in 'http://physionet.org/content/mitdb'
        pn_dir='mitdb'.
    delete_file : bool, optional
        Whether to delete the saved .wav file (False) or not (True)
        after being imported.

    Returns
    -------
    record : Record
        A WFDB Record object.

    Notes
    -----
    Files that can be processed successfully using `read_wav` always have exactly
    three chunks (a header chunk, a format chunk, and a data chunk).  In .wav
    files, binary data are always written in little-endian format (least
    significant byte first). The format of `read_wav`'s input files is as follows::

        [Header chunk]
        Bytes  0 -  3: "RIFF" [4 ASCII characters]
        Bytes  4 -  7: L-8 (number of bytes to follow in the file, excluding bytes 0-7)
        Bytes  8 - 11: "WAVE" [4 ASCII characters]

        [Format chunk]
        Bytes 12 - 15: "fmt " [4 ASCII characters, note trailing space]
        Bytes 16 - 19: 16 (format chunk length in bytes, excluding bytes 12-19)
        Bytes 20 - 35: format specification, consisting of:
        Bytes 20 - 21: 1 (format tag, indicating no compression is used)
        Bytes 22 - 23: number of signals (1 - 65535)
        Bytes 24 - 27: sampling frequency in Hz (per signal)
                       Note that the sampling frequency in a .wav file must be an
                       integer multiple of 1 Hz, a restriction that is not imposed
                       by MIT (WFDB) format.
        Bytes 28 - 31: bytes per second (sampling frequency * frame size in bytes)
        Bytes 32 - 33: frame size in bytes
        Bytes 34 - 35: bits per sample (ADC resolution in bits)
                       Note that the actual ADC resolution (e.g., 12) is written in
                       this field, although each output sample is right-padded to fill
                       a full (16-bit) word. A resolution of 8 bits or fewer is
                       written as 16. (.wav format allows for 8, 16, 24, and 32 bits
                       per sample)

        [Data chunk]
        Bytes 36 - 39: "data" [4 ASCII characters]
        Bytes 40 - 43: L-44 (number of bytes to follow in the data chunk)
        Bytes 44 - L-1: sample data, consisting of:
        Bytes 44 - 45: sample 0, channel 0
        Bytes 46 - 47: sample 0, channel 1
        ... etc. (same order as in a multiplexed WFDB signal file)

    Examples
    --------
    >>> from contextlib import redirect_stdout
    >>> from io import StringIO
    >>> from wfdb.io.convert import read_wav, wfdb_to_wav
    >>> wfdb_to_wav('100', pn_dir='mitdb', sampto=1000)
    >>> with redirect_stdout(StringIO()):
    ...     record = read_wav('100.wav')

    """
    if not record_name.endswith(".wav"):
        raise Exception("Name of the input file must end in .wav")

    _check_source_pn_dir(record_name, pn_dir)
    if pn_dir is not None:
        if "." not in pn_dir:
            dir_list = pn_dir.split("/")
            pn_dir = posixpath.join(
                dir_list[0], download.get_version(dir_list[0]), *dir_list[1:]
            )

        # Currently must download file to read it though can give the
        # user the option to delete it immediately afterwards
        with download._open_pn_file(pn_dir, record_name) as f:
            open(record_name, "wb").write(f.read())

    wave_file = _open_input_file(record_name)
    file_size = wave_file.seek(0, os.SEEK_END)
    wave_file.seek(0)
    record_name_out = _split_path(record_name)[1].replace("-", "_").replace(".wav", "")

    chunk_ID = "".join([s.decode() for s in struct.unpack(">4s", wave_file.read(4))])
    if chunk_ID != "RIFF":
        raise Exception(f"{record_name} is not a .wav-format file")

    correct_chunk_size = file_size - 8
    chunk_size = struct.unpack("<I", wave_file.read(4))[0]
    if chunk_size != correct_chunk_size:
        raise Exception(
            f"Header chunk has incorrect length (is {chunk_size} should be {correct_chunk_size})"
        )

    fmt = struct.unpack(">4s", wave_file.read(4))[0].decode()
    if fmt != "WAVE":
        raise Exception(f"{record_name} is not a .wav-format file")

    subchunk1_ID = struct.unpack(">4s", wave_file.read(4))[0].decode()
    if subchunk1_ID != "fmt ":
        raise Exception("Format chunk missing or corrupt")

    subchunk1_size = struct.unpack("<I", wave_file.read(4))[0]
    audio_format = struct.unpack("<H", wave_file.read(2))[0]
    if audio_format > 1:
        print(f"PCM has compression of {audio_format}")

    if (subchunk1_size != 16) or (audio_format != 1):
        raise Exception(f"Unsupported format {audio_format}")

    num_channels = struct.unpack("<H", wave_file.read(2))[0]
    if num_channels == 1:
        print("Reading Mono formatted .wav file...")
    elif num_channels == 2:
        print("Reading Stereo formatted .wav file...")
    else:
        print(f"Reading {num_channels}-channel formatted .wav file...")

    sample_rate = struct.unpack("<I", wave_file.read(4))[0]
    print(f"Sample rate: {sample_rate}")
    byte_rate = struct.unpack("<I", wave_file.read(4))[0]
    print(f"Byte rate: {byte_rate}")
    block_align = struct.unpack("<H", wave_file.read(2))[0]
    print(f"Block align: {block_align}")
    bits_per_sample = struct.unpack("<H", wave_file.read(2))[0]
    print(f"Bits per sample: {bits_per_sample}")
    # I wish this were more precise but unfortunately some information
    # is lost in .wav files which is needed for these calculations
    if bits_per_sample <= 8:
        adc_res = 8
        adc_gain = 12.5
    elif bits_per_sample <= 16:
        adc_res = 16
        adc_gain = 6400
    else:
        raise Exception(f"Unsupported resolution ({bits_per_sample} bits/sample)")

    if block_align != (num_channels * int(adc_res / 8)):
        raise Exception(f"Format chunk of {block_align} has incorrect frame length")

    subchunk2_ID = struct.unpack(">4s", wave_file.read(4))[0].decode()
    if subchunk2_ID != "data":
        raise Exception("Format chunk missing or corrupt")

    correct_subchunk2_size = file_size - 44
    subchunk2_size = struct.unpack("<I", wave_file.read(4))[0]
    # RIFF pads odd-length chunks to a word boundary; the pad byte is not part
    # of the chunk size. Files without the pad byte are still accepted.
    has_padding = (
        subchunk2_size % 2 == 1 and correct_subchunk2_size == subchunk2_size + 1
    )
    if subchunk2_size != correct_subchunk2_size and not has_padding:
        raise Exception(
            f"Data chunk has incorrect length.. (is {subchunk2_size} should be {correct_subchunk2_size})"
        )
    sig_len = int(subchunk2_size / block_align)

    data = wave_file.read()
    wave_file.close()
    # The samples are returned as stored, as if read as format 16 (signed
    # little-endian) or format 80 (offset binary) samples, like wav2mit does.
    count = sig_len * num_channels
    if adc_res == 16:
        samples = np.frombuffer(data, dtype="<i2", count=count)
    else:
        samples = np.frombuffer(data, dtype="u1", count=count).astype(np.int16) - 128
    sig_data = samples.reshape((-1, num_channels)).astype(np.int16)

    init_value = [int(s[0]) for s in np.transpose(sig_data)]
    checksum = _checksums(sig_data)  # not all values correct?

    if pn_dir is not None and delete_file:
        os.remove(record_name)

    record = Record(
        record_name=record_name_out,
        n_sig=num_channels,
        fs=sample_rate,
        samps_per_frame=num_channels * [1],
        counter_freq=None,
        base_counter=None,
        sig_len=sig_len,
        base_time=None,
        base_date=None,
        comments=[],
        sig_name=num_channels * [None],
        p_signal=None,
        d_signal=sig_data,
        e_p_signal=None,
        e_d_signal=None,
        file_name=num_channels * [record_name_out + ".dat"],
        fmt=num_channels * ["16" if (adc_res == 16) else "80"],
        skew=num_channels * [None],
        byte_offset=num_channels * [None],
        adc_gain=num_channels * [adc_gain],
        baseline=num_channels * [0 if (adc_res == 16) else 128],
        units=num_channels * [None],
        adc_res=num_channels * [adc_res],
        adc_zero=num_channels * [0 if (adc_res == 16) else 128],
        init_value=init_value,
        checksum=checksum,
        block_size=num_channels * [0],
    )

    return record
