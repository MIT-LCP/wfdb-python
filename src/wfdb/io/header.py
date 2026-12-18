"""Module for parsing header files.

This module will eventually replace _header.py

"""

import datetime
import re


class HeaderSyntaxError(ValueError):
    """Invalid syntax found in a WFDB header file."""


def _decode_header_bytes(content: bytes) -> str:
    """Decode a whole header as UTF-8, falling back to Latin-1."""
    try:
        return content.decode("utf-8")
    except UnicodeDecodeError:
        return content.decode("latin-1")


# Record line pattern. Format:
# RECORD_NAME/NUM_SEG NUM_SIG SAMP_FREQ/COUNT_FREQ(BASE_COUNT_VAL) SAMPS_PER_SIG
# BASE_TIME BASE_DATE
# Numeric fields must match complete numbers. Base time and date are kept as
# whole tokens so that unsupported formats can still be ignored with warnings.
_NUMBER = r"(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
_SIGNED_NUMBER = rf"-?{_NUMBER}"

rx_record = re.compile(
    rf"""
    [ \t]* (?P<record_name>[-\w]+)
           /?(?P<n_seg>\d*)
    [ \t]+ (?P<n_sig>\d+)
    (?:
        [ \t]+ (?P<fs>{_NUMBER})
        (?: /? (?P<counter_freq>{_SIGNED_NUMBER})
            (?: \( (?P<base_counter>{_SIGNED_NUMBER}) \) )?
        )?
        (?:
            [ \t]+ (?P<sig_len>\d+)
            (?: [ \t]+ (?P<base_time>\S+)
                (?: [ \t]+ (?P<base_date>\S+) )?
            )?
        )?
    )?
    [ \t]*
    """,
    re.VERBOSE,
)

# Signal line pattern. Format:
# FILE_NAME FORMATxSAMP_PER_FRAME:SKEW+BYTE_OFFSET ADC_GAIN(BASELINE)/UNITS ADC_RES
# ADC_ZERO CHECKSUM BLOCK_SIZE DESCRIPTION
# Units without a slash are accepted immediately after a baseline.
rx_signal = re.compile(
    rf"""
    [ \t]* (?P<file_name>~?[-\w]*\.?[\w]*)
    [ \t]+ (?P<fmt>\d+)
           x?(?P<samps_per_frame>\d*)
           :?(?P<skew>\d*)
           \+?(?P<byte_offset>\d*)
    (?:
        [ \t]+ (?P<adc_gain>{_SIGNED_NUMBER})
               (?: \( (?P<baseline>-?\d*) \) )?
               (?P<units>(?: / \S* | (?<=\)) [^\s/]+ ))?
        (?:
            [ \t]+ (?P<adc_res>\d*)
            [ \t]* (?P<adc_zero>-?\d*)
            [ \t]* (?P<init_value>-?\d*)
            [ \t]* (?P<checksum>-?\d*)
            [ \t]* (?P<block_size>-?\d*)
            [ \t]* (?P<sig_name>[\S]?[^\t\n\r\f\v]*)
        )?
    )?
    [ \t]*
    """,
    re.VERBOSE,
)

# Segment line
rx_segment = re.compile(
    r"""
    [ \t]* (?P<seg_name>[-\w]*~?)
    [ \t]+ (?P<seg_len>\d+)
    [ \t]*
    """,
    re.VERBOSE,
)


def wfdb_strptime(time_string: str) -> datetime.time:
    """Given a time string in an acceptable WFDB format, return a datetime.time object.

    Valid formats: SS, MM:SS, HH:MM:SS, all with and without microsec.

    Parameters
    ----------
    time_string : str
        The time to be converted to a datetime.time object.

    Returns
    -------
    datetime.time object
        The time converted from str format.

    """
    n_colons = time_string.count(":")

    if n_colons == 0:
        time_fmt = "%S"
    elif n_colons == 1:
        time_fmt = "%M:%S"
    elif n_colons == 2:
        time_fmt = "%H:%M:%S"

    if "." in time_string:
        time_fmt += ".%f"

    return datetime.datetime.strptime(time_string, time_fmt).time()


def parse_header_content(
    header_content: str,
) -> tuple[list[str], list[str]]:
    """Parse the text of a header file.

    Parameters
    ----------
    header_content: str
        The string content of the full header file

    Returns
    -------
    header_lines : List[str]
        A list of all the non-comment lines
    comment_lines : List[str]
        A list of all the comment lines

    """
    header_lines, comment_lines = [], []
    for raw_line in header_content.split("\n"):
        line = raw_line.removesuffix("\r")
        stripped = line.strip()
        # Comment line
        if stripped.startswith("#"):
            comment_lines.append(line.lstrip())
        # Non-empty non-comment line = header line.
        elif stripped:
            header_lines.append(stripped)

    return header_lines, comment_lines
