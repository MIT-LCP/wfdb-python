import datetime
import functools
import math
import os
import posixpath
import re
import struct

import numpy as np
import pandas as pd

from wfdb.io import download
from wfdb.io._coreio import (
    _check_source_pn_dir,
    _open_input_file,
    _split_path,
    warn_deprecated_pn_dir,
)
from wfdb.io._signal import BIT_RES, _checksum, _digi_nan
from wfdb.io.annotation import Annotation, format_ann_from_df, wrann
from wfdb.io.record import SIG_UNITS, Record, rdrecord


def _startdate_year(record_id):
    """Return the year in the EDF+ Startdate of a recording identification.

    Parameters
    ----------
    record_id : str
        The local recording identification field of the EDF header.

    Returns
    -------
    int
        The four-digit year of the Startdate subfield.

    """
    fields = record_id.split()
    if len(fields) >= 2 and fields[0] == "Startdate":
        year = fields[1].split("-")[-1]
        if len(year) == 4 and year.isdigit():
            return int(year)
    raise ValueError(
        "The start date has the year 'yy', but the recording identification "
        "has no EDF+ Startdate with a four-digit year"
    )


def _start_offset(annotation_bytes):
    """Return the start of an EDF+ recording after the time in its header.

    The header gives the start to the whole second. The first data record opens
    with an empty annotation, whose onset is the rest of the start time.

    Parameters
    ----------
    annotation_bytes : bytes
        The content of the annotation channels in the first data record.

    Returns
    -------
    float
        The offset in seconds, or 0 if there is no such annotation.

    """
    match = re.match(rb"\x00*([+-]?\d+(?:\.\d*)?)\x14\x14", annotation_bytes)
    return float(match[1]) if match else 0.0


def _block_duration_field(block_frames, fs):
    """Return the duration of a data block as text for the EDF header.

    Parameters
    ----------
    block_frames : int
        The number of frames in each data block.
    fs : float
        The number of frames per second.

    Returns
    -------
    str
        The duration in seconds, as precise as the 8 characters of the header
        field allow.

    """
    duration = block_frames / fs
    for precision in range(8, 0, -1):
        field = f"{duration:.{precision}g}"
        if len(field) <= 8:
            break
    return field


def _physical_range_fields(physical_min, physical_max):
    """Return a physical range as text for the EDF header.

    Both ends are rounded to the same decimal place, so that rounding a range
    around 0 does not shift the signal.

    Parameters
    ----------
    physical_min : float
        The physical value of the digital minimum.
    physical_max : float
        The physical value of the digital maximum.

    Returns
    -------
    list of str
        The two ends, as precise as the 8 characters of their header fields
        allow.

    """
    values = [physical_min, physical_max]
    decimals = 7 - math.floor(math.log10(max(abs(v) for v in values)))
    while True:
        fields = []
        for value in values:
            field = f"{value:.{max(decimals, 0)}f}"
            if "." in field:
                field = field.rstrip("0").rstrip(".")
            if len(field) > 8:
                # An exponent is shorter for very large and very small values
                field = f"{value * 10.0**decimals:.0f}e{-decimals}"
            fields.append(field)
        if all(len(field) <= 8 for field in fields):
            return fields
        decimals -= 1


@warn_deprecated_pn_dir
def read_edf(
    record_name,
    pn_dir=None,
    header_only=False,
    verbose=False,
    rdedfann_flag=False,
    encoding="iso8859-1",
):
    """Read a EDF format file into a WFDB Record.

    Many EDF files contain signals at widely varying sampling frequencies.
    `read_edf` handles these properly, but the default behavior of most WFDB
    applications is to read such data in low-resolution mode (in which all
    signals are resampled at the lowest sampling frequency used for any signal
    in the record). This is almost certainly not what you want if, for
    example, the record contains EEG signals sampled at 200 Hz and body
    temperature sampled at 1 Hz; by default, applications such as `rdsamp`
    will resample the EEGs (and any other signals in the record) at 1 Hz. To
    avoid this behavior, you can set `smooth_frames` to False (high resolution)
    provided by `rdrecord` and a few other WFDB applications.

    Note that applications built using version 3.1.0 and later versions of
    the WFDB-Python library can read EDF files directly, so that the conversion
    performed by `read_edf` is no longer necessary. However, one can still use
    this function to produce WFDB-compatible files from EDF files if desired.

    If an EDF channel has an inverted physical range, its WFDB digital scale
    is reflected so the returned record has a positive gain. Physical signals
    are unchanged. The shared WFDB signal file uses format 32 if any converted
    sample would be invalid in format 16. EDF's -32768 is a valid sample, but
    WFDB format 16 reserves it for missing samples.

    EDF+ annotation channels contain text, not signals. They are excluded from
    the returned Record and do not determine its sampling frequency. For an
    annotation-only file, `header_only=True` reports no signal rate and a full
    signal read raises ValueError; use `rdedfann` to read its annotations.

    If an EDF+ recording starts partway through a second, `base_time` includes
    the fraction, which the file gives in its first data record.

    Parameters
    ----------
    record_name : str
        The path of the input EDF file to be read, including its
        extension. This can also be a cloud URI, such as
        'physionet://chbmit/1.0.0/chb01/chb01_01.edf' or 's3://...', which
        is read without saving a copy of the file. With `header_only`,
        only the header is read, and the first data record if the file has
        annotations.
    pn_dir : str, optional
        Option used to stream data from Physionet. The Physionet
        database directory from which to find the required record files.
        eg. For record '100' in 'http://physionet.org/content/mitdb'
        pn_dir='mitdb'.
    header_only : bool, optional
        Whether to only return the header information (True) or not (False).
        If true, this function will only return `['fs', 'sig_len', 'n_sig',
        'base_date', 'base_time', 'units', 'sig_name', 'comments']`.
    verbose : bool, optional
        Whether to print all the information read about the file (True) or
        not (False).
    rdedfann_flag : bool, optional
        Whether the function is being called by `rdedfann` or the user. If it
        is being called by the user and the file has annotations, then warn
        them that the EDF file has annotations and that they should use
        `rdedfann` instead.
    encoding : str, optional
        The encoding to use for strings in the header. Although the edf
        specification requires ascii strings, some files do not adhere to it.

    Returns
    -------
    record : dict, optional
        All of the record information needed to generate MIT formatted files.
        Only returns if 'record_only' is set to True, else generates the
        corresponding .dat and .hea files. This record file will not match the
        `rdrecord` output since it will only give us the digital signal for now.

    Notes
    -----
    The entire file is composed of (seen here: https://www.edfplus.info/specs/edf.html)::

        HEADER RECORD (we suggest to also adopt the 12 simple additional EDF+ specs)
        8 ascii : version of this data format (0)
        80 ascii : local patient identification
            (mind item 3 of the additional EDF+ specs)
        80 ascii : local recording identification
            (mind item 4 of the additional EDF+ specs)
        8 ascii : startdate of recording (dd.mm.yy)
            (mind item 2 of the additional EDF+ specs)
        8 ascii : starttime of recording (hh.mm.ss)
        8 ascii : number of bytes in header record
        44 ascii : reserved
        8 ascii : number of data records
            (-1 if unknown, obey item 10 of the additional EDF+ specs)
        8 ascii : duration of a data record, in seconds
        4 ascii : number of signals (ns) in data record
        ns * 16 ascii : ns * label (e.g. EEG Fpz-Cz or Body temp)
            (mind item 9 of the additional EDF+ specs)
        ns * 80 ascii : ns * transducer type (e.g. AgAgCl electrode)
        ns * 8 ascii : ns * physical dimension (e.g. uV or degreeC)
        ns * 8 ascii : ns * physical minimum (e.g. -500 or 34)
        ns * 8 ascii : ns * physical maximum (e.g. 500 or 40)
        ns * 8 ascii : ns * digital minimum (e.g. -2048)
        ns * 8 ascii : ns * digital maximum (e.g. 2047)
        ns * 80 ascii : ns * prefiltering (e.g. HP:0.1Hz LP:75Hz)
        ns * 8 ascii : ns * nr of samples in each data record
        ns * 32 ascii : ns * reserved

        DATA RECORD
        nr of samples[1] * integer : first signal in the data record
        nr of samples[2] * integer : second signal
        ..
        ..
        nr of samples[ns] * integer : last signal

        Bytes   0 - 127: descriptive text
        Bytes 128 - 131: master tag (data type = matrix)
        Bytes 132 - 135: master tag (data size)
        Bytes 136 - 151: array flags (4 byte tag with data type, 4 byte
                         tag with subelement size, 8 bytes of content)
        Bytes 152 - 167: array dimension (4 byte tag with data type, 4
                         byte tag with subelement size, 8 bytes of content)
        Bytes 168 - 183: array name (4 byte tag with data type, 4 byte
                         tag with subelement size, 8 bytes of content)
        Bytes 184 - ...: array content (4 byte tag with data type, 4 byte
                         tag with subelement size, ... bytes of content)

    Examples
    --------
    >>> from wfdb.io.convert import read_edf
    >>> record = read_edf('x001_FAROS.edf',
    ...                    pn_dir='simultaneous-measurements/raw_data')

    """
    _check_source_pn_dir(record_name, pn_dir)
    if pn_dir is not None:
        if "." not in pn_dir:
            dir_list = pn_dir.split("/")
            pn_dir = posixpath.join(
                dir_list[0], download.get_version(dir_list[0]), *dir_list[1:]
            )

        # Currently must download file for MNE to read it though can give the
        # user the option to delete it immediately afterwards
        with download._open_pn_file(pn_dir, record_name) as f:
            open(record_name, "wb").write(f.read())

    # Open the desired file
    edf_file = _open_input_file(record_name)

    # Version of this data format (8 bytes)
    version = struct.unpack("<8s", edf_file.read(8))[0].decode(encoding)

    # Check to see that the input is an EDF file. (This check will detect
    # most but not all other types of files.)
    if version != "0       ":
        raise Exception("Input does not appear to be EDF -- no conversion attempted")
    else:
        if verbose:
            print(f"EDF version number: {version.strip()}")

    # Local patient identification (80 bytes)
    patient_id = struct.unpack("<80s", edf_file.read(80))[0].decode(encoding)
    if verbose:
        print(f"Patient ID: {patient_id}")

    # Local recording identification (80 bytes)
    # Bob Kemp recommends using this field to encode the start date
    # including an abbreviated month name in English and a full (4-digit)
    # year, as is done here if this information is available in the input
    # record. EDF+ requires this.
    record_id = struct.unpack("<80s", edf_file.read(80))[0].decode(encoding)
    if verbose:
        print(f"Recording ID: {record_id}")

    # Start date of recording (dd.mm.yy) (8 bytes)
    start_date = struct.unpack("<8s", edf_file.read(8))[0].decode(encoding)
    if verbose:
        print(f"Recording Date: {start_date}")
    start_day, start_month, start_year = start_date.split(".")
    start_day = int(start_day)
    start_month = int(start_month)
    if start_year.strip().lower() == "yy":
        # EDF+ writes "yy" for a year outside 1985 to 2084 and gives the
        # full year in the Startdate of the recording identification.
        start_year = _startdate_year(record_id)
    else:
        # EDF reads a two-digit year 85 to 99 as 1985 to 1999 and 00 to 84 as
        # 2000 to 2084.
        start_year = int(start_year)
        if start_year < 100:
            start_year += 1900 if start_year >= 85 else 2000

    # Start time of recording (hh.mm.ss) (8 bytes)
    start_time = struct.unpack("<8s", edf_file.read(8))[0].decode(encoding)
    if verbose:
        print(f"Recording Time: {start_time}")
    start_hour, start_minute, start_second = [int(i) for i in start_time.split(".")]

    # Number of bytes in header (8 bytes)
    header_bytes = int(struct.unpack("<8s", edf_file.read(8))[0].decode(encoding))
    if verbose:
        print(f"Number of bytes in header record: {header_bytes}")

    # Reserved (44 bytes)
    reserved_notes = (
        struct.unpack("<44s", edf_file.read(44))[0].decode(encoding).strip()
    )
    if reserved_notes[:5] == "EDF+C":
        # The file is EDF compatible and will work without issue
        # See: Bob Kemp, Jesus Olivan, European data format ‘plus’ (EDF+), an
        #      EDF alike standard format for the exchange of physiological
        #      data, Clinical Neurophysiology, Volume 114, Issue 9, 2003,
        #      Pages 1755-1761, ISSN 1388-2457
        pass
    elif reserved_notes[:5] == "EDF+D":
        raise Exception("EDF+ File: interrupted data records (not currently supported)")
    else:
        if verbose:
            print(f"Free Space: {reserved_notes}")

    # Number of blocks (-1 if unknown) (8 bytes)
    num_blocks = int(struct.unpack("<8s", edf_file.read(8))[0].decode(encoding))
    if verbose:
        print(f"Number of data records: {num_blocks}")
    if num_blocks == -1:
        raise Exception("Number of data records in unknown (not currently supported)")

    # Duration of a block, in seconds (8 bytes)
    block_duration = float(struct.unpack("<8s", edf_file.read(8))[0].decode(encoding))
    if verbose:
        print(f"Duration of each data record in seconds: {block_duration}")
    if block_duration <= 0.0:
        block_duration = 1.0

    # Number of signals (4 bytes)
    n_sig = int(struct.unpack("<4s", edf_file.read(4))[0].decode(encoding))
    if verbose:
        print(f"Number of signals: {n_sig}")
    if n_sig < 1:
        raise Exception("Done: not any signals left to read")

    # Label (e.g., EEG FpzCz or Body temp) (16 bytes each)
    sig_name = []
    for _ in range(n_sig):
        temp_sig = struct.unpack("<16s", edf_file.read(16))[0].decode(encoding).strip()
        if temp_sig == "EDF Annotations" and not rdedfann_flag:
            print(
                "*** This may be an EDF+ Annotation file instead, please see "
                "the `rdedfann` function. ***"
            )
        sig_name.append(temp_sig)
    if verbose:
        print(f"Signal Labels: {sig_name}")

    # Transducer type (e.g., AgAgCl electrode) (80 bytes each)
    transducer_types = []
    for _ in range(n_sig):
        transducer_types.append(
            struct.unpack("<80s", edf_file.read(80))[0].decode(encoding).strip()
        )
    if verbose:
        print(f"Transducer Types: {transducer_types}")

    # Physical dimension (e.g., uV or degreeC) (8 bytes each)
    physical_dims = []
    for _ in range(n_sig):
        physical_dims.append(
            struct.unpack("<8s", edf_file.read(8))[0].decode(encoding).strip()
        )
    if verbose:
        print(f"Physical Dimensions: {physical_dims}")

    # Physical minimum (e.g., -500 or 34) (8 bytes each)
    physical_min = np.array([])
    for _ in range(n_sig):
        physical_min = np.append(
            physical_min,
            float(struct.unpack("<8s", edf_file.read(8))[0].decode(encoding)),
        )
    if verbose:
        print(f"Physical Minimums: {physical_min}")

    # Physical maximum (e.g., 500 or 40) (8 bytes each)
    physical_max = np.array([])
    for _ in range(n_sig):
        physical_max = np.append(
            physical_max,
            float(struct.unpack("<8s", edf_file.read(8))[0].decode(encoding)),
        )
    if verbose:
        print(f"Physical Maximums: {physical_max}")

    # Digital minimum (e.g., -2048) (8 bytes each)
    digital_min = np.array([])
    for _ in range(n_sig):
        digital_min = np.append(
            digital_min,
            float(struct.unpack("<8s", edf_file.read(8))[0].decode(encoding)),
        )
    if verbose:
        print(f"Digital Minimums: {digital_min}")

    # Digital maximum (e.g., 2047) (8 bytes each)
    digital_max = np.array([])
    for _ in range(n_sig):
        digital_max = np.append(
            digital_max,
            float(struct.unpack("<8s", edf_file.read(8))[0].decode(encoding)),
        )
    if verbose:
        print(f"Digital Maximums: {digital_max}")

    # Prefiltering (e.g., HP:0.1Hz LP:75Hz) (80 bytes each)
    prefilter_info = []
    for _ in range(n_sig):
        prefilter_info.append(
            struct.unpack("<80s", edf_file.read(80))[0].decode(encoding).strip()
        )
    if verbose:
        print(f"Prefiltering Information: {prefilter_info}")

    # Number of samples per block (8 bytes each)
    samps_per_block = []
    for _ in range(n_sig):
        samps_per_block.append(
            int(struct.unpack("<8s", edf_file.read(8))[0].decode(encoding))
        )
    if verbose:
        print(f"Number of Samples per Record: {samps_per_block}")

    # The last 32*nsig bytes in the header are unused
    for _ in range(n_sig):
        struct.unpack("<32s", edf_file.read(32))[0].decode(encoding)

    # Annotation samples hold text bytes, not physiologic signal samples.
    # Keep the original block layout for extracting their raw bytes below.
    edf_samps_per_block = samps_per_block
    annotation_channels = [
        i for i, name in enumerate(sig_name) if name == "EDF Annotations"
    ]
    signal_channels = [
        i for i, name in enumerate(sig_name) if name != "EDF Annotations"
    ]
    sig_name = [sig_name[i] for i in signal_channels]
    physical_dims = [physical_dims[i] for i in signal_channels]
    physical_min = physical_min[signal_channels]
    physical_max = physical_max[signal_channels]
    digital_min = digital_min[signal_channels]
    digital_max = digital_max[signal_channels]
    samps_per_block = [samps_per_block[i] for i in signal_channels]
    n_sig = len(signal_channels)

    # Pre-process the acquired data before creating the record
    record_name_out = _split_path(record_name)[1].replace("-", "_").replace(".edf", "")
    # Each EDF data record contains a whole number of samples per signal.
    # Their greatest common divisor gives the number of WFDB frames per record,
    # even when the EDF data-record duration implies a fractional frame rate.
    if n_sig:
        frames_per_block = functools.reduce(math.gcd, samps_per_block)
        fs = frames_per_block / block_duration
        if fs.is_integer():
            fs = int(fs)
        samps_per_frame = [s // frames_per_block for s in samps_per_block]
        sig_len = num_blocks * frames_per_block
    else:
        fs = None
        samps_per_frame = []
        sig_len = 0
    base_time = datetime.time(start_hour, start_minute, start_second)
    base_date = datetime.date(start_year, start_month, start_day)
    file_name = n_sig * [record_name_out + ".dat"]
    skew = n_sig * [None]
    byte_offset = n_sig * [None]
    adc_gain_all = (digital_max - digital_min) / (physical_max - physical_min)
    inverted = adc_gain_all < 0
    adc_gain = [float(format(abs(a), ".12g")) for a in adc_gain_all]
    # EDF permits a fractional offset, whereas WFDB stores an integer baseline.
    # Use the exact offset to decode physical samples and round only the
    # baseline stored in the Record metadata. Reflect inverted channels around
    # the midpoint of their digital range to keep every sample within 16 bits.
    edf_baseline = digital_max - physical_max * adc_gain_all
    reflected_baseline = np.where(
        inverted, digital_min + digital_max - edf_baseline, edf_baseline
    )
    baseline = np.rint(reflected_baseline).astype("int64").tolist()

    units = n_sig * [""]
    for i, f in enumerate(physical_dims):
        if f == "n/a":
            label = sig_name[i].lower().split()[0]
            if label in list(SIG_UNITS.keys()):
                units[i] = SIG_UNITS[label]
            else:
                units[i] = "n/a"
        else:
            f = f.replace("µ", "u")  # Maybe more weird symbols to check for?
            if f == "":
                units[i] = "mV"
            else:
                units[i] = f

    # The difference between inclusive digital extrema is one less than the
    # number of possible values. Its bit length is the required resolution.
    adc_res = [int(span).bit_length() for span in (digital_max - digital_min)]
    adc_zero = [int(f) for f in ((digital_max + 1 + digital_min) / 2)]
    block_size = n_sig * [0]

    # The first data record of an EDF+ file has the exact start time
    block_bytes = 2 * sum(edf_samps_per_block) if annotation_channels else 0
    first_block = edf_file.read(block_bytes)
    edges = 2 * np.cumsum([0, *edf_samps_per_block])
    start_offset = _start_offset(
        b"".join(first_block[edges[i] : edges[i + 1]] for i in annotation_channels)
    )
    base_datetime = datetime.datetime(
        start_year,
        start_month,
        start_day,
        start_hour,
        start_minute,
        start_second,
    ) + datetime.timedelta(seconds=start_offset)
    base_time = base_datetime.time()
    base_date = base_datetime.date()

    if header_only:
        edf_file.close()
        return {
            "fs": fs,
            "sig_len": sig_len,
            "n_sig": n_sig,
            "base_date": base_date,
            "base_time": base_time,
            "units": units,
            "sig_name": sig_name,
            "comments": [],
        }

    if not n_sig and not rdedfann_flag:
        edf_file.close()
        raise ValueError("EDF file has no signal channels; use rdedfann()")

    # Read all the data records, ignoring a final odd byte
    edf_file.seek(-len(first_block), os.SEEK_CUR)
    data = edf_file.read()
    temp_sig_data = np.frombuffer(data, dtype="<i2", count=len(data) // 2)
    temp_sig_data = temp_sig_data.reshape((-1, sum(edf_samps_per_block)))
    temp_all_sigs = np.hsplit(temp_sig_data, np.cumsum(edf_samps_per_block)[:-1])

    if rdedfann_flag:
        annotation_bytes = b"".join(
            temp_all_sigs[i][block].tobytes()
            for block in range(num_blocks)
            for i in annotation_channels
        )

    if not n_sig:
        edf_file.close()
        record = Record(
            record_name=record_name_out,
            n_sig=0,
            fs=None,
            sig_len=0,
            base_time=base_time,
            base_date=base_date,
            sig_name=[],
        )
        record._edf_annotation_bytes = annotation_bytes
        record._edf_start_offset = start_offset
        return record

    temp_all_sigs = [temp_all_sigs[i] for i in signal_channels]
    sig_data = np.empty((sig_len, n_sig))
    uniform_rate = all(spf == samps_per_frame[0] for spf in samps_per_frame)
    for i in range(n_sig):
        if uniform_rate:
            sig_data[:, i] = (
                temp_all_sigs[i].flatten().astype(np.int64) - edf_baseline[i]
            ) / adc_gain_all[i]
        else:
            temp_sig_data = temp_all_sigs[i].flatten()

            if samps_per_frame[i] == 1:
                sig_data[:, i] = (
                    temp_sig_data.astype(np.int64) - edf_baseline[i]
                ) / adc_gain_all[i]
            else:
                frames = temp_sig_data.reshape(sig_len, samps_per_frame[i])
                mean_digital = frames.mean(axis=1)
                sig_data[:, i] = (mean_digital - edf_baseline[i]) / adc_gain_all[i]

    # Use the same gain, baseline, and rounding as Record.adc() so the
    # metadata describes the digital samples that wrsamp() will write.
    # Convert one channel at a time to limit peak memory for large EDF files.
    written_min = []
    written_max = []
    init_value = []
    checksum = []
    for i, channel in enumerate(sig_data.T):
        digital = np.rint(channel * adc_gain[i] + baseline[i]).astype("int64")
        written_min.append(digital.min())
        written_max.append(digital.max())
        init_value.append(int(digital[0]))
        checksum.append(_checksum(digital))

    # Format 16 reserves -32768 for missing samples, and baseline rounding
    # can push a converted sample beyond its signed 16-bit range.
    needs_32 = any(
        lo <= -32768 or hi > 32767 for lo, hi in zip(written_min, written_max)
    )
    fmt = n_sig * (["32"] if needs_32 else ["16"])

    edf_file.close()

    record = Record(
        record_name=record_name_out,
        n_sig=n_sig,
        fs=fs,
        samps_per_frame=samps_per_frame,
        counter_freq=None,
        base_counter=None,
        sig_len=sig_len,
        base_time=base_time,
        base_date=base_date,
        comments=[],
        sig_name=sig_name,  # Remove whitespace to make compatible later?
        p_signal=sig_data,
        d_signal=None,
        e_p_signal=None,
        e_d_signal=None,
        file_name=n_sig * [record_name_out + ".dat"],
        fmt=fmt,
        skew=n_sig * [None],
        byte_offset=n_sig * [None],
        adc_gain=adc_gain,
        baseline=baseline,
        units=units,
        adc_res=adc_res,
        adc_zero=[
            int(digital_min[i] + digital_max[i] - adc_zero[i])
            if inverted[i]
            else adc_zero[i]
            for i in range(n_sig)
        ],
        init_value=init_value,
        checksum=checksum,
        block_size=n_sig * [0],
    )

    record.base_datetime = base_datetime

    if rdedfann_flag:
        record._edf_annotation_bytes = annotation_bytes
        record._edf_start_offset = start_offset

    return record


@warn_deprecated_pn_dir
def wfdb_to_edf(
    record_name,
    pn_dir=None,
    sampfrom=0,
    sampto=None,
    channels=None,
    output_filename="",
    edf_plus=False,
):
    """Convert a WFDB record to an EDF file.

    These programs convert EDF (European Data Format) files into WFDB-compatible files
    (as used in PhysioNet) and vice versa. European Data Format (EDF) was originally
    designed for storage of polysomnograms.

    Note that WFDB format does not include a standard way to specify the
    transducer type or the prefiltering specification; these parameters are
    not preserved by these conversion programs. Also note that use of the
    standard signal and unit names specified for EDF is permitted but not
    enforced by `wfdb_to_edf`.

    EDF has no value for missing samples. They are written as the digital value
    -32768, whatever the format of the WFDB record, as WFDB's ``mit2edf`` does.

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
        default value of '', then the output filename will be 'REC.edf'.
    edf_plus : bool, optional
        Whether to write the output file in EDF (False) or EDF+ (True) format.

    Returns
    -------
    N/A

    Notes
    -----
    The entire file is composed of (seen here: https://www.edfplus.info/specs/edf.html)::

        HEADER RECORD (we suggest to also adopt the 12 simple additional EDF+ specs)
        8 ascii : version of this data format (0)
        80 ascii : local patient identification
            (mind item 3 of the additional EDF+ specs)
        80 ascii : local recording identification
            (mind item 4 of the additional EDF+ specs)
        8 ascii : startdate of recording (dd.mm.yy)
            (mind item 2 of the additional EDF+ specs)
        8 ascii : starttime of recording (hh.mm.ss)
        8 ascii : number of bytes in header record
        44 ascii : reserved
        8 ascii : number of data records
            (-1 if unknown, obey item 10 of the additional EDF+ specs)
        8 ascii : duration of a data record, in seconds
        4 ascii : number of signals (ns) in data record
        ns * 16 ascii : ns * label (e.g. EEG Fpz-Cz or Body temp)
            (mind item 9 of the additional EDF+ specs)
        ns * 80 ascii : ns * transducer type (e.g. AgAgCl electrode)
        ns * 8 ascii : ns * physical dimension (e.g. uV or degreeC)
        ns * 8 ascii : ns * physical minimum (e.g. -500 or 34)
        ns * 8 ascii : ns * physical maximum (e.g. 500 or 40)
        ns * 8 ascii : ns * digital minimum (e.g. -2048)
        ns * 8 ascii : ns * digital maximum (e.g. 2047)
        ns * 80 ascii : ns * prefiltering (e.g. HP:0.1Hz LP:75Hz)
        ns * 8 ascii : ns * nr of samples in each data record
        ns * 32 ascii : ns * reserved

        DATA RECORD
        nr of samples[1] * integer : first signal in the data record
        nr of samples[2] * integer : second signal
        ..
        ..
        nr of samples[ns] * integer : last signal

        Bytes   0 - 127: descriptive text
        Bytes 128 - 131: master tag (data type = matrix)
        Bytes 132 - 135: master tag (data size)
        Bytes 136 - 151: array flags (4 byte tag with data type, 4 byte
                         tag with subelement size, 8 bytes of content)
        Bytes 152 - 167: array dimension (4 byte tag with data type, 4
                         byte tag with subelement size, 8 bytes of content)
        Bytes 168 - 183: array name (4 byte tag with data type, 4 byte
                         tag with subelement size, 8 bytes of content)
        Bytes 184 - ...: array content (4 byte tag with data type, 4 byte
                         tag with subelement size, ... bytes of content)

    Examples
    --------
    >>> from contextlib import redirect_stdout
    >>> from io import StringIO
    >>> from wfdb.io.convert import wfdb_to_edf
    >>> with redirect_stdout(StringIO()):
    ...     wfdb_to_edf('100', pn_dir='mitdb', sampto=1000)

    The output file name is '100.edf'

    """
    record = rdrecord(
        record_name,
        pn_dir=pn_dir,
        sampfrom=sampfrom,
        sampto=sampto,
        smooth_frames=False,
        channels=channels,
    )
    record_name_out = _split_path(record_name)[1].replace("-", "_")

    # Maximum data block length, in bytes
    edf_max_block = 61440

    # Convert to the expected month name formatting
    month_names = [
        "JAN",
        "FEB",
        "MAR",
        "APR",
        "MAY",
        "JUN",
        "JUL",
        "AUG",
        "SEP",
        "OCT",
        "NOV",
        "DEC",
    ]

    # Calculate block duration. (In the EDF spec, blocks are called "records"
    # or "data records", but this would be confusing here since "record"
    # refers to the entire recording -- so here we say "blocks".)
    samples_per_frame = sum(record.samps_per_frame)

    # i.e., The number of frames per minute, divided by 60
    frames_per_minute = record.fs * 60 + 0.5
    frames_per_second = frames_per_minute / 60

    # Ten seconds
    frames_per_block = 10 * frames_per_second + 0.5

    # EDF specifies 2 bytes per sample
    bytes_per_block = int(2 * samples_per_frame * frames_per_block)

    # Blocks would be too long -- reduce their length by a factor of 10
    while bytes_per_block > edf_max_block:
        frames_per_block /= 10
        bytes_per_block = samples_per_frame * 2 * frames_per_block

    if (frames_per_block < 1) and (bytes_per_block < edf_max_block / 60):
        # The number of frames/minute
        frames_per_block = frames_per_minute
        bytes_per_block = 2 * samples_per_frame * frames_per_block

    if bytes_per_block > edf_max_block:
        print(
            "Can't convert record %s to EDF: EDF blocks can't be larger "
            f"than {edf_max_block} bytes, but each input frame requires {samples_per_frame * 2} bytes.  Use "
            "'channels' to select a subset of the input signals or trim "
            "using 'sampfrom' and 'sampto'."
        )

    # A block holds a whole number of frames, and its duration gives the sampling
    # frequency when the file is read. If the duration does not fit exactly in
    # the 8 characters of its header field, use the largest block of up to ten
    # seconds for which it does. If there is none, keep the rounded duration.
    block_frames = int(frames_per_block)
    seconds_per_block = _block_duration_field(block_frames, record.fs)
    if block_frames / float(seconds_per_block) != record.fs:
        max_frames = min(edf_max_block // (2 * samples_per_frame), int(10 * record.fs))
        for frames in range(max_frames, 0, -1):
            field = _block_duration_field(frames, record.fs)
            if frames / float(field) == record.fs:
                block_frames = frames
                seconds_per_block = field
                break
    bytes_per_block = 2 * samples_per_frame * block_frames

    # Calculate the number of blocks to be written. The calculation rounds
    # up so that we don't lose any frames, even if the number of frames is not
    # an exact multiple of block_frames
    total_frames = record.sig_len
    num_blocks = (total_frames + block_frames - 1) // block_frames

    digital_min = []
    digital_max = []
    physical_min = []
    physical_max = []
    # Calculate the physical and digital extrema
    for i in range(record.n_sig):
        # An ADC resolution that is omitted or 0 is unknown, so use the resolution
        # of the signal format. EDF stores up to 16 bits.
        adc_res = min(record.adc_res[i] or BIT_RES[record.fmt[i]], 16)
        # Determine the physical and digital extrema
        adc_zero = record.adc_zero[i] or 0
        digital_max.append(int(adc_zero + (1 << (adc_res - 1)) - 1))
        digital_min.append(int(adc_zero - (1 << (adc_res - 1))))
        physical_max.append((digital_max[i] - record.baseline[i]) / record.adc_gain[i])
        physical_min.append((digital_min[i] - record.baseline[i]) / record.adc_gain[i])
    physical_fields = [
        _physical_range_fields(pmin, pmax)
        for pmin, pmax in zip(physical_min, physical_max)
    ]

    # The maximum record name length to write is 80 bytes
    if len(record_name_out) > 80:
        record_name_write = record_name_out[:79] + "\0"
    else:
        record_name_write = record_name_out

    # The maximum signal name length to write is 16 bytes
    sig_name_write = len(record.sig_name) * []
    for s in record.sig_name:
        # The label is left blank if the header has no signal description
        s = s or ""
        if len(s) > 16:
            sig_name_write.append(s[:15] + "\0")
        else:
            sig_name_write.append(s)

    # The maximum units length to write is 8 bytes
    units_write = len(record.units) * []
    for s in record.units:
        if len(s) > 8:
            units_write.append(s[:7] + "\0")
        else:
            units_write.append(s)

    # Configure the output datetime. Without a start date, use the start of
    # the EDF epoch, but keep the start time if the record has one.
    has_start_date = record.base_date is not None
    if has_start_date:
        start_day = record.base_date.day
        start_month = record.base_date.month
        start_year = record.base_date.year
    else:
        start_day = 1
        start_month = 1
        start_year = 1985
    if record.base_time is not None:
        start_second = record.base_time.second
        start_minute = record.base_time.minute
        start_hour = record.base_time.hour
    else:
        start_second = 0
        start_minute = 0
        start_hour = 0

    # Determine the number of bytes in the header
    header_bytes = 256 * (record.n_sig + 1)

    # Determine the number of samples per data record
    samps_per_record = []
    for spf in record.samps_per_frame:
        samps_per_record.append(block_frames * spf)

    # Determine the output data
    # NOTE: The output data will be close (+-1) but not equal due to the
    #       inappropriate rounding done by record.adc()
    #       For example...
    #           Mismatched elements: 862881 / 24168000 (3.57%)
    #           Max absolute difference: 1
    #           Max relative difference: 0.0212766
    #            x: array([ 53, -28,  14, ..., 884, 898, 898], dtype=int16)
    #            y: array([ 53, -28,  14, ..., 884, 898, 898], dtype=int16)
    if record.e_p_signal is not None:
        temp_data = record.adc(expanded=True)
    else:
        temp_data = record.adc()
        temp_data = [v for v in np.transpose(temp_data)]

    # Each WFDB format has its own value for missing samples. Write -32768 for all
    # of them, as mit2edf does.
    for sig, fmt in zip(temp_data, record.fmt):
        invalid = _digi_nan(fmt)
        if invalid is not None:
            sig[sig == invalid] = -32768

    # EDF stores 16-bit samples, and casting would wrap larger values silently
    for sig, name in zip(temp_data, record.sig_name):
        if len(sig) and (np.min(sig) < -32768 or np.max(sig) > 32767):
            raise ValueError(
                f"EDF stores 16-bit samples, but signal {name!r} has digital "
                f"values from {np.min(sig)} to {np.max(sig)}, outside -32768 to "
                "32767"
            )

    # Start writing the file
    if output_filename == "":
        output_filename = record_name_out + ".edf"

    with open(output_filename, "wb") as f:
        print(
            "Converting record {} to {} ({} mode)".format(
                record_name, output_filename, "EDF+" if edf_plus else "EDF"
            )
        )

        # Version of this data format (8 bytes)
        f.write(struct.pack("<8s", b"0").replace(b"\x00", b"\x20"))

        # Local patient identification (80 bytes)
        f.write(
            struct.pack("<80s", f"{record_name_write}".encode("ascii")).replace(
                b"\x00", b"\x20"
            )
        )

        # Local recording identification (80 bytes)
        # Bob Kemp recommends using this field to encode the start date
        # including an abbreviated month name in English and a full (4-digit)
        # year, as is done here if this information is available in the input
        # record. EDF+ requires this.
        if has_start_date:
            f.write(
                struct.pack(
                    "<80s",
                    f"Startdate {start_day:02d}-{month_names[start_month - 1]}-{start_year}".encode(
                        "ascii"
                    ),
                ).replace(b"\x00", b"\x20")
            )
        else:
            f.write(
                struct.pack("<80s", b"Startdate not recorded").replace(b"\x00", b"\x20")
            )
            if edf_plus:
                print("WARNING: EDF+ requires start date (not specified)")

        # Start date of recording (dd.mm.yy) (8 bytes). EDF+ reads a two-digit
        # year as 1985 to 2084 and asks for the literal "yy" outside that
        # range, where only the Startdate above gives the year.
        if 1985 <= start_year <= 2084:
            year_field = f"{start_year % 100:02d}"
        else:
            year_field = "yy"
        f.write(
            struct.pack(
                "<8s",
                f"{start_day:02d}.{start_month:02d}.{year_field}".encode("ascii"),
            ).replace(b"\x00", b"\x20")
        )

        # Start time of recording (hh.mm.ss) (8 bytes)
        f.write(
            struct.pack(
                "<8s",
                f"{start_hour:02d}.{start_minute:02d}.{start_second:02d}".encode(
                    "ascii"
                ),
            ).replace(b"\x00", b"\x20")
        )

        # Number of bytes in header (8 bytes)
        f.write(
            struct.pack("<8s", f"{header_bytes:d}".encode("ascii")).replace(
                b"\x00", b"\x20"
            )
        )

        # Reserved (44 bytes)
        if edf_plus:
            f.write(struct.pack("<44s", b"EDF+C").replace(b"\x00", b"\x20"))
        else:
            f.write(struct.pack("<44s", b"").replace(b"\x00", b"\x20"))

        # Number of blocks (-1 if unknown) (8 bytes)
        f.write(
            struct.pack("<8s", f"{num_blocks:d}".encode("ascii")).replace(
                b"\x00", b"\x20"
            )
        )

        # Duration of a block, in seconds (8 bytes)
        f.write(
            struct.pack("<8s", seconds_per_block.encode("ascii")).replace(
                b"\x00", b"\x20"
            )
        )

        # Number of signals (4 bytes)
        f.write(
            struct.pack("<4s", f"{record.n_sig:d}".encode("ascii")).replace(
                b"\x00", b"\x20"
            )
        )

        # Label (e.g., EEG FpzCz or Body temp) (16 bytes each)
        for i in sig_name_write:
            f.write(
                struct.pack("<16s", f"{i}".encode("ascii")).replace(b"\x00", b"\x20")
            )

        # Transducer type (e.g., AgAgCl electrode) (80 bytes each)
        for _ in range(record.n_sig):
            f.write(
                struct.pack("<80s", b"transducer type not recorded").replace(
                    b"\x00", b"\x20"
                )
            )

        # Physical dimension (e.g., uV or degreeC) (8 bytes each)
        for i in units_write:
            f.write(
                struct.pack("<8s", f"{i}".encode("ascii")).replace(b"\x00", b"\x20")
            )

        # Physical minimum (e.g., -500 or 34) (8 bytes each)
        for pmin, _ in physical_fields:
            f.write(struct.pack("<8s", pmin.encode("ascii")).replace(b"\x00", b"\x20"))

        # Physical maximum (e.g., 500 or 40) (8 bytes each)
        for _, pmax in physical_fields:
            f.write(struct.pack("<8s", pmax.encode("ascii")).replace(b"\x00", b"\x20"))

        # Digital minimum (e.g., -2048) (8 bytes each)
        for dmin in digital_min:
            f.write(
                struct.pack("<8s", f"{dmin:d}".encode("ascii")).replace(
                    b"\x00", b"\x20"
                )
            )

        # Digital maximum (e.g., 2047) (8 bytes each)
        for dmax in digital_max:
            f.write(
                struct.pack("<8s", f"{dmax:d}".encode("ascii")).replace(
                    b"\x00", b"\x20"
                )
            )

        # Prefiltering (e.g., HP:0.1Hz LP:75Hz) (80 bytes each)
        for _ in range(record.n_sig):
            f.write(
                struct.pack("<80s", b"prefiltering not recorded").replace(
                    b"\x00", b"\x20"
                )
            )

        # Number of samples per block (8 bytes each)
        for spr in samps_per_record:
            f.write(
                struct.pack("<8s", f"{spr:d}".encode("ascii")).replace(b"\x00", b"\x20")
            )

        # The last 32*nsig bytes in the header are unused
        for _ in range(record.n_sig):
            f.write(struct.pack("<32s", b"").replace(b"\x00", b"\x20"))

        # Reuse one EDF block. Each signal has a fixed place in it, even
        # when the last block needs padding at the end of each signal.
        block = np.empty(sum(samps_per_record), dtype="<i2")
        for i in range(num_blocks):
            offset = 0
            for sig, count in zip(temp_data, samps_per_record):
                part = sig[i * count : (i + 1) * count]
                block[offset : offset + len(part)] = part
                if len(part) < count:
                    block[offset + len(part) : offset + count] = -32768
                offset += count
            f.write(block)

    print(f"Header block size: {(record.n_sig + 1) * 256:d} bytes")
    print(
        f"Data block size: {seconds_per_block} seconds ({block_frames:d} frames or {bytes_per_block:d} bytes)"
    )
    print(
        "Recording length: {:d} ({:d} data blocks, {:d} frames, {:d} bytes)".format(
            sum(
                [
                    num_blocks,
                    num_blocks * block_frames,
                    num_blocks * bytes_per_block,
                ]
            ),
            num_blocks,
            num_blocks * block_frames,
            num_blocks * bytes_per_block,
        )
    )
    print(
        f"Total length of file to be written: {(record.n_sig + 1) * 256 + num_blocks * bytes_per_block:d} bytes"
    )

    if edf_plus:
        print(
            "WARNING: EDF+ requires the subject's gender, birthdate, and name, as "
            "well as additional information about the recording that is not usually "
            "available. This information is not saved in the output file even if "
            "available. EDF+ also requires the use of standard names for signals and "
            "for physical units;  these requirements are not enforced by this program. "
            "To make the output file fully EDF+ compliant, its header must be edited "
            "manually."
        )

        if "EDF-Annotations" not in record.sig_name:
            print(
                "WARNING: The output file does not include EDF annotations, which are required for EDF+."
            )

    # Check that all characters in the header are valid (printable ASCII
    # between 32 and 126 inclusive). Note that this test does not prevent
    # generation of files containing invalid characters; it merely warns
    # the user if this has happened.
    header_test = open(output_filename, "rb").read((record.n_sig + 1) * 256)
    for i, val in enumerate(header_test):
        if (val < 32) or (val > 126):
            print(f"WARNING: output contains an invalid character, {val}, at byte {i}")


@warn_deprecated_pn_dir
def rdedfann(
    record_name,
    pn_dir=None,
    delete_file=True,
    info_only=True,
    record_only=False,
    verbose=False,
    encoding=None,
    fs=None,
):
    """Return the annotation information from an EDF+ file.

    The file contains annotations (with the signal name given as 'EDF Annotations'). The
    information that is returned if `info_only` is set to True is::

        {
            'onset_time': list of %H:%M:%S.fff strings denoting the annotation
                          onset times from the first sample,
            'sample_num': list of annotation onset sample numbers using `fs`,
                          rounded to the nearest sample (half-sample ties to
                          even). For annotation-only files without `fs`,
                          values are None,
            'fs': the sampling frequency used for `sample_num`, or None,
            'comment': list of comments (`aux_note`) for the annotations,
            'duration': list of floats denoting the duration of the event
        }

    Else, this function will return either the WFDB Annotation format of the
    information of the file if `record_only` is set to True, or nothing if
    neither are set to True though a WFDB Annotation file will be created.

    Onsets count from the first sample of the file. If the recording starts
    partway through a second, the EDF+ file counts them from the whole second
    before, and that fraction is subtracted.

    If `fs` differs from the WFDB frame rate, annotation sample numbers are not
    frame indexes in the Record returned by `read_edf`. Divide by the
    annotation rate to align their times; `plot_wfdb` does this conversion.
    When saving an object returned by `record_only=True`, use
    ``annotation.wrann(write_fs=True)`` to retain its time resolution.

    Parameters
    ----------
    record_name : str
        The path of the input EDF file to be read, including its
        extension. This can also be a cloud URI, such as
        'physionet://chbmit/1.0.0/chb01/chb01_01.edf' or 's3://...', which
        is read without saving a copy of the file.
    pn_dir : str, optional
        Option used to stream data from Physionet. The Physionet
        database directory from which to find the required record files.
        eg. For record '100' in 'http://physionet.org/content/mitdb'
        pn_dir='mitdb'.
    delete_file : bool, optional
        Whether to delete the EDF file downloaded from PhysioNet after
        reading it. A local input file is never deleted.
    info_only : bool, optional
        Return, strictly, the information contained in the file as formatted
        by the original WFDB package. Must not be True if `record_only` is
        True.
    record_only : bool, optional
        Whether to only return the annotation information (True) or not
        (False). If False, this function will generate a WFDB-formatted
        annotation file. If True, it will return the object returned if that
        file were read with `rdann`. Must not be True if `info_only` is True.
    verbose : bool, optional
        Whether to print all the information read about the file (True) or
        not (False).
    encoding : str, optional
        Override the encoding of both header strings and annotation text.
        By default, headers use ISO-8859-1 for compatibility and EDF+
        annotation text uses UTF-8, as required by the format.
    fs : float, optional
        Sampling frequency for annotation sample numbers. By default, use the
        fastest physiologic signal rate, which may exceed the WFDB frame rate
        returned by `read_edf`. Annotation-only files have no signal rate;
        provide this value to produce sample numbers or a WFDB Annotation
        object/file.

    Returns
    -------
    N/A : dict, Annotation, optional
        If 'info_only' is set to True, return all of the annotation
        information needed to generate WFDB-formatted annotation files.
        If 'record_only' is set to True, return the WFDB-formatted annotation
        object generated by the `rdann` output. If none are set to True, write
        the WFDB-formatted annotation file.

    Notes
    -----
    The entire file is composed of (seen here:
    https://www.edfplus.info/specs/edfplus.html#edfplusannotations)::

        HEADER RECORD (we suggest to also adopt the 12 simple additional EDF+ specs)
        8 ascii : version of this data format (0)
        80 ascii : local patient identification
            (mind item 3 of the additional EDF+ specs)
        80 ascii : local recording identification
            (mind item 4 of the additional EDF+ specs)
        8 ascii : startdate of recording (dd.mm.yy)
            (mind item 2 of the additional EDF+ specs)
        8 ascii : starttime of recording (hh.mm.ss)
        8 ascii : number of bytes in header record
        44 ascii : reserved
        8 ascii : number of data records
            (-1 if unknown, obey item 10 of the additional EDF+ specs)
        8 ascii : duration of a data record, in seconds
        4 ascii : number of signals (ns) in data record
        ns * 16 ascii : ns * label (must be 'EDF Annotations')
        ns * 80 ascii : ns * transducer type (must be whitespace)
        ns * 8 ascii : ns * physical dimension (must be whitespace)
        ns * 8 ascii : ns * physical minimum
            (e.g. -500 or 34, different than physical maximum)
        ns * 8 ascii : ns * physical maximum
            (e.g. 500 or 40, different than physical minimum)
        ns * 8 ascii : ns * digital minimum (must be -32768)
        ns * 8 ascii : ns * digital maximum (must be 32767)
        ns * 80 ascii : ns * prefiltering (must be whitespace)
        ns * 8 ascii : ns * nr of samples in each data record
        ns * 32 ascii : ns * reserved

        ANNOTATION RECORD

    Examples
    --------
    Read annotations from a published EDF+ file on PhysioNet:

    >>> from wfdb.io.convert import rdedfann
    >>> ann_info = rdedfann('test_edfann.edf',
    ...                     pn_dir='wfdb-python/4.1.0/sample-data')

    """
    # Some preliminary checks
    if info_only and record_only:
        raise Exception(
            "Both `info_only` and `record_only` are set. Only one can be set at a time."
        )

    # According to the EDF+ docs:
    #   "The coding is EDF compatible in the sense that old EDF software would
    #    simply treat this 'EDF Annotations' signal as if it were a (strange-
    #    looking) ordinary signal"
    header_encoding = "iso8859-1" if encoding is None else encoding
    annotation_encoding = "utf-8" if encoding is None else encoding
    rec = read_edf(
        record_name,
        pn_dir=pn_dir,
        verbose=verbose,
        rdedfann_flag=True,
        encoding=header_encoding,
    )
    if pn_dir is not None and delete_file:
        os.remove(record_name)

    if fs is not None and (not np.isfinite(fs) or fs <= 0):
        raise ValueError("fs must be a positive, finite sampling frequency")
    if fs is not None:
        sample_fs = fs
    elif rec.fs is not None:
        sample_fs = rec.fs * max(rec.samps_per_frame)
    else:
        sample_fs = None
    if sample_fs is None and not info_only:
        raise ValueError("fs is required to write annotation-only EDF files")

    # EDF+ annotation characters are packed into the two bytes of each digital
    # sample. Split TALs and fields at their byte delimiters before decoding
    # text, so punctuation inside an annotation cannot be mistaken for a TAL.
    onsets = []
    onset_times = []
    sample_nums = []
    comments = []
    durations = []
    for tal in rec._edf_annotation_bytes.split(b"\x00"):
        if not tal:
            continue
        fields = tal.split(b"\x14")
        if len(fields) < 2:
            continue
        timestamp = fields[0].split(b"\x15", 1)
        onset = float(timestamp[0].decode("ascii")) - rec._edf_start_offset
        duration = float(timestamp[1].decode("ascii")) if len(timestamp) == 2 else 0.0
        # Round to whole milliseconds before splitting so 59.9999 s formats as
        # 00:01:00.000 rather than 00:00:60.000, and -0.0001 s drops the sign.
        total_ms = round(abs(onset) * 1000)
        sign = "-" if onset < 0 and total_ms else ""
        hours, rem_ms = divmod(total_ms, 3_600_000)
        minutes, rem_ms = divmod(rem_ms, 60_000)
        seconds, ms = divmod(rem_ms, 1000)
        onset_time = f"{sign}{hours:02d}:{minutes:02d}:{seconds:02d}.{ms:03d}"
        sample_num = None if sample_fs is None else int(np.rint(onset * sample_fs))
        for annotation in fields[1:]:
            if not annotation:
                continue
            comment = annotation.decode(annotation_encoding)
            if verbose:
                print(f"{onset_time}\t{sample_num}\t{comment}\t\tduration: {duration}")
            onsets.append(onset)
            onset_times.append(onset_time)
            sample_nums.append(sample_num)
            comments.append(comment)
            durations.append(duration)

    if info_only:
        return {
            "onset_time": onset_times,
            "sample_num": sample_nums,
            "fs": sample_fs,
            "comment": comments,
            "duration": durations,
        }
    else:
        df_in = pd.DataFrame(
            data={
                "onset": onsets,
                "duration": durations,
                "description": comments,
            }
        )
        df_out = format_ann_from_df(df_in)
        # Remove extension from input file name
        record_name = _split_path(record_name)[1].split(".")[0]
        extension = "atr"
        sample = np.rint(df_out["onset"].to_numpy() * sample_fs).astype(np.int64)
        # Assume each annotation is a comment
        symbol = ['"'] * len(df_out.index)
        subtype = np.array([22] * len(df_out.index))
        # Assume each annotation belongs with the 1st channel
        chan = np.array([0] * len(df_out.index))
        num = np.array([0] * len(df_out.index))
        aux_note = df_out["description"].tolist()

        if record_only:
            return Annotation(
                record_name=record_name,
                extension=extension,
                sample=sample,
                symbol=symbol,
                subtype=subtype,
                chan=chan,
                num=num,
                aux_note=aux_note,
                fs=sample_fs,
            )
        else:
            wrann(
                record_name,
                extension,
                sample=sample,
                symbol=symbol,
                subtype=subtype,
                chan=chan,
                num=num,
                aux_note=aux_note,
                fs=sample_fs,
            )
