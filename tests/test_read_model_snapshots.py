"""Compare selected reads with checked-in v5.17.0 results."""

import contextlib
import dataclasses
import datetime
import hashlib
import io
import json
import math
import os
from pathlib import Path

import numpy as np
import pytest

import wfdb
from wfdb.io._header import _ParsedSignalLine

CASES = {
    "single_basic": ("sample-data/100", {"stop": 8}),
    "single_selected": (
        "sample-data/100",
        {"start": 10, "stop": 20, "channels": [1, 0]},
    ),
    "single_mixed": (
        "sample-data/mixedsignals",
        {"start": 10, "stop": 20, "channels": [3, 0]},
    ),
    "single_frame": ("sample-data/test01_00s_frame", {"stop": 3}),
    "single_skew_raw": (
        "sample-data/100skew",
        {"start": 10, "stop": 20, "signal_alignment": "raw"},
    ),
    "single_name_ignore": (
        "sample-data/100",
        {
            "stop": 8,
            "channel_names": ["V5", "__missing__"],
            "missing_channels": "ignore",
        },
    ),
    "single_format_8": ("sample-data/binformats", {"stop": 8, "channels": [0]}),
    "single_format_24": ("sample-data/n8_evoked_raw_95_F1_R9", {"stop": 8}),
    "multi_fixed_boundary": (
        "sample-data/multi-segment/fixed1/v102s",
        {"start": 74996, "stop": 75004, "channels": [3, 0]},
    ),
    "multi_fixed_later": (
        "sample-data/multi-segment/fixed1/v102s",
        {"start": 150000, "stop": 150008, "channels": [3, 0]},
    ),
    "multi_041s_boundary": (
        "sample-data/multi-segment/041s/041s",
        {"start": 996, "stop": 1004, "channels": [3, 0]},
    ),
    "multi_variable_names": (
        "sample-data/multi-segment/s25047/s25047-2704-05-04-10-44",
        {"start": 0, "stop": 8, "channel_names": ["ABP", "II"]},
    ),
    "multi_variable_empty_selection": (
        "sample-data/multi-segment/p000878/p000878-2137-10-26-16-57",
        {"stop": 5, "force_channels": False},
    ),
    "multi_variable_boundary_one": (
        "sample-data/multi-segment/s00001/s00001-2896-10-10-00-31",
        {"start": 14428364, "stop": 14428375},
    ),
    "multi_variable_boundary_two": (
        "sample-data/multi-segment/s00001/s00001-2896-10-10-00-31",
        {"start": 2225802, "stop": 2225810},
    ),
}
VARIANTS = tuple(
    (case, kind, layout)
    for case in CASES
    for kind in ("physical", "digital")
    for layout in ("uniform", "expanded")
)
FIXTURE = Path(__file__).parent / "fixtures" / "read_model_v5_17.json"
V5_18_FIXTURE = Path(__file__).parent / "fixtures" / "read_record_v5_18.json"
FORMAT8_CONVERSION = {
    "uniform": [
        {
            "dtype": "int64",
            "shape": [8, 1],
            "values_sha256": (
                "8f1aa32f34cd3ef3691134ee7ed3e8e20f2df69878158068f3250aadffc5a812"
            ),
            "mask_sha256": (
                "cfcb69713fbcb862e9607600587f5aac68bb1dc08513d8b4dd7e41241d6bd8bf"
            ),
        }
    ],
    "expanded": [
        {
            "dtype": "int64",
            "shape": [8],
            "values_sha256": (
                "0b88fe727df6606696b8ad899d6507b68563500cb0459fd1488f2a6c0e8335e3"
            ),
            "mask_sha256": (
                "7fe209e574482ef4592b6473712609057c29dc3e5abea3d89698865e32580b92"
            ),
        }
    ],
}
FORMAT24_COMMENT_HASHES = {
    ("physical", "uniform"): (
        "f105d391baeae7114d8207b6a11c6bef67191e8cd9ce9670e1c9273aa9e94d80",
        "1cde6e921b91b58242572f4dcfdbc17f6e326580ff9fac919465e32d6a5e998d",
    ),
    ("physical", "expanded"): (
        "b427f0db5968dc18baf299f1121b778bfbf4d76e4c4fc973e2b49b2547b065c0",
        "f82d7896a91186adae84a55ca79c14d8012cc79ba62de5e99ca85e7153e080d5",
    ),
    ("digital", "uniform"): (
        "a5a0996f7fcb88a7bb3bd9dacb176029edae0f637445d2be748cde0d075d5139",
        "e2dd9f5f3193ca39716012433145f998fce8bca6ff4624b4767817f127fb25fe",
    ),
    ("digital", "expanded"): (
        "e6fc8f90e0b4606337e48df96da42e77e1787a79cf1e34cb7f987dc836f5b73e",
        "50b9f324ea99548e9cc9daf6b6564900d42626d0e2496f0ec1885666452a45ba",
    ),
}
FORMAT24_SOURCE_HASH = (
    "ed8aa3c182d0a9c3cd328eb666700d85af609a839b65934efbb7c3f5ab87420a"
)
DEFAULT_METADATA_CASES = {
    "single_format_24",
    "multi_fixed_boundary",
    "multi_fixed_later",
    "multi_041s_boundary",
    "multi_variable_names",
    "multi_variable_boundary_one",
    "multi_variable_boundary_two",
}
DEFAULT_SOURCE_CASES = {
    "single_format_24",
    "multi_fixed_boundary",
    "multi_fixed_later",
}
EMPTY_SELECTION_ERROR = {
    "error_type": "ValueError",
    "error": "No selected channels are present in the requested sample range",
    "stdout": "",
}


def _plain(value):
    """Convert metadata and provenance to stable JSON-compatible values."""
    if dataclasses.is_dataclass(value):
        return {
            field.name: _plain(getattr(value, field.name))
            for field in dataclasses.fields(value)
            if not (
                isinstance(value, _ParsedSignalLine) and field.name == "uncalibrated"
            )
        }
    if isinstance(value, np.ndarray):
        return _array_snapshot(value)
    if isinstance(value, np.generic):
        return _plain(value.item())
    if isinstance(value, (datetime.date, datetime.time)):
        return value.isoformat()
    if isinstance(value, (tuple, list)):
        return [_plain(item) for item in value]
    if isinstance(value, dict):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, float):
        if math.isnan(value):
            return "NaN"
        if math.isinf(value):
            return "Infinity" if value > 0 else "-Infinity"
        return round(value, 12)
    if value is None or isinstance(value, (bool, int, str)):
        return value
    raise TypeError(f"Unsupported snapshot value: {type(value).__name__}")


def _digest(value, *, unsigned_checksums=False):
    """Hash normalized samples independently from their missing mask."""
    value = _released_comments(_plain(value))
    if unsigned_checksums:
        value = _unsigned_checksums(value)
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def _released_comments(value):
    """Give comments as the released readers did.

    Readers now keep the space after "#", which the releases dropped. Removing
    it keeps the comparison of everything else with the releases.
    """
    if isinstance(value, dict):
        return {
            key: (
                [comment.removeprefix(" ") for comment in item]
                if key == "comments" and isinstance(item, list)
                else _released_comments(item)
            )
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [_released_comments(item) for item in value]
    return value


def _unsigned_checksums(value):
    """Give checksums in the unsigned form that the released readers computed.

    Checksums computed for a selected range are now signed 16-bit integers,
    as header files give them. Mapping them back to 0 to 65535 keeps the
    comparison of every other field with the releases. Only the read's own
    fields are mapped (its metadata and legacy record), not the checksums
    of the source header in its provenance.
    """
    if isinstance(value, dict):
        return {
            key: (
                [None if c is None else c % 65536 for c in item]
                if key == "checksum" and isinstance(item, list)
                else (
                    item % 65536
                    if key == "checksum" and isinstance(item, int)
                    else _unsigned_checksums(item)
                )
            )
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [_unsigned_checksums(item) for item in value]
    return value


def _array_snapshot(array):
    values = np.asarray(np.ma.getdata(array))
    mask = np.ma.getmaskarray(array)
    return {
        "dtype": str(values.dtype),
        "shape": list(values.shape),
        "values_sha256": _digest(values.tolist()),
        "mask_sha256": _digest(mask.tolist()),
    }


def _metadata_snapshot(metadata):
    """Keep useful fields readable while hashing the complete metadata."""
    return {
        "record_name": metadata.record_name,
        "n_frames": metadata.n_frames,
        "n_signals": metadata.n_signals,
        "fs": _plain(metadata.fs),
        "channel_names": [channel.name for channel in metadata.signals],
        "loaded_forms": list(metadata.loaded_forms),
        "all_fields_sha256": _digest(metadata, unsigned_checksums=True),
    }


def _provenance_snapshot(read):
    """Keep source coordinates readable and hash every source field."""
    source = (
        read.source_header,
        read.source_signal_header,
        read.source_selection,
        read.source_segments,
    )
    return {
        "source_record_name": (
            None if read.source_header is None else read.source_header.record_name
        ),
        "source_signal_record_name": (
            None
            if read.source_signal_header is None
            else read.source_signal_header.record_name
        ),
        "selection": _plain(read.source_selection),
        "segments": _plain(read.source_segments),
        "all_fields_sha256": _digest(source),
    }


def snapshot(case, kind, layout):
    """Fingerprint one read without creating a legacy Record for comparison."""
    path, options = CASES[case]
    output = io.StringIO()
    with contextlib.redirect_stdout(output):
        try:
            read = wfdb.read_record(path, kind=kind, layout=layout, **options)
        except Exception as error:
            result = {
                "error_type": type(error).__name__,
                "error": str(error).replace(os.getcwd(), "<ROOT>"),
            }
        else:
            arrays = read.signals.values
            arrays = arrays if isinstance(arrays, tuple) else (arrays,)
            operation = read.to_physical if kind == "digital" else read.to_digital
            try:
                converted = operation()
            except Exception as error:
                conversion = {"error_type": type(error).__name__, "error": str(error)}
            else:
                converted_arrays = converted.signals.values
                converted_arrays = (
                    converted_arrays
                    if isinstance(converted_arrays, tuple)
                    else (converted_arrays,)
                )
                conversion = [_array_snapshot(array) for array in converted_arrays]
            try:
                legacy = read.to_legacy_record()
            except Exception as error:
                legacy_projection = {
                    "error_type": type(error).__name__,
                    "error": str(error),
                }
            else:
                fields = _plain(vars(legacy))
                if fields.get("checksum") is not None:
                    fields["checksum"] = [
                        None if c is None else c % 65536 for c in fields["checksum"]
                    ]
                legacy_projection = _digest(fields)
            result = {
                "arrays": [_array_snapshot(array) for array in arrays],
                "conversion": conversion,
                "legacy_fields_sha256": legacy_projection,
                "metadata": _metadata_snapshot(read.metadata),
                "provenance": _provenance_snapshot(read),
            }
    result["stdout"] = output.getvalue()
    return result


def _compare_with_old_defaults(actual, expected, case):
    """Keep old sample checks while allowing the #937 header field changes."""
    if case in DEFAULT_METADATA_CASES and "metadata" in actual:
        actual["metadata"].pop("all_fields_sha256")
        expected["metadata"].pop("all_fields_sha256")
    if case in DEFAULT_SOURCE_CASES and "provenance" in actual:
        actual["provenance"].pop("all_fields_sha256")
        expected["provenance"].pop("all_fields_sha256")
    assert actual == expected


@pytest.mark.parametrize(("case", "kind", "layout"), VARIANTS)
def test_read_matches_v5_17_snapshot(case, kind, layout):
    """Selected values, masks, metadata and provenance match the release."""
    expected = json.loads(FIXTURE.read_text())[f"{case}:{kind}:{layout}"]
    if case == "single_format_8" and kind == "physical":
        # v5.17.0 raised TypeError even without missing samples. The format 8
        # conversion fix intentionally returns these exact digital values.
        assert expected["conversion"]["error_type"] == "TypeError"
        expected["conversion"] = FORMAT8_CONVERSION[layout]
    if case == "single_format_24":
        # Its source comment begins with ##. The reader now removes just the
        # comment marker, retaining the second # in metadata and provenance.
        metadata_hash, legacy_hash = FORMAT24_COMMENT_HASHES[kind, layout]
        expected["metadata"]["all_fields_sha256"] = metadata_hash
        expected["provenance"]["all_fields_sha256"] = FORMAT24_SOURCE_HASH
        expected["legacy_fields_sha256"] = legacy_hash
    if case == "multi_variable_empty_selection":
        # v5.17.0 printed to stdout, then returned an empty uniform result or
        # raised IndexError for expanded layout. Both now raise ValueError.
        assert expected["stdout"].startswith("No signals of the desired channels")
        assert expected.get("error_type") == (
            "IndexError" if layout == "expanded" else None
        )
        assert snapshot(case, kind, layout) == EMPTY_SELECTION_ERROR
        return
    if case == "multi_variable_boundary_two" and kind == "digital":
        # #933 now rescales these segments to the layout calibration.
        assert expected["error_type"] == "Exception"
        actual = snapshot(case, kind, layout)
        assert "error_type" not in actual
        return
    if case in ("multi_variable_names", "multi_variable_boundary_one") and kind == (
        "digital"
    ):
        # Values and source coordinates are unchanged. Channel calibration
        # now comes from the layout header, which also changes conversion and
        # legacy-projection diagnostics.
        actual = snapshot(case, kind, layout)
        for field in ("arrays", "provenance", "stdout"):
            assert actual[field] == expected[field]
        return
    _compare_with_old_defaults(snapshot(case, kind, layout), expected, case)


@pytest.mark.parametrize(("case", "kind", "layout"), VARIANTS)
def test_read_record_matches_v5_18_read_signals(case, kind, layout):
    """The 6.0 reader retains 5.18.0 values, masks, and metadata."""
    expected = json.loads(V5_18_FIXTURE.read_text())[f"{case}:{kind}:{layout}"]
    if case == "multi_variable_boundary_two" and kind == "digital":
        # The released reader rejected this calibration mismatch.
        assert expected["error_type"] == "ValueError"
        assert "error_type" not in snapshot(case, kind, layout)
        return
    if case in ("multi_variable_names", "multi_variable_boundary_one") and kind == (
        "digital"
    ):
        actual = snapshot(case, kind, layout)
        for field in ("arrays", "provenance", "stdout"):
            assert actual[field] == expected[field]
        return
    if case == "single_format_24":
        # #923 preserves the second # in this header's comment. The release
        # snapshot predates that intended change to metadata and provenance.
        metadata_hash, legacy_hash = FORMAT24_COMMENT_HASHES[kind, layout]
        expected["metadata"]["all_fields_sha256"] = metadata_hash
        expected["provenance"]["all_fields_sha256"] = FORMAT24_SOURCE_HASH
        expected["legacy_fields_sha256"] = legacy_hash
    _compare_with_old_defaults(snapshot(case, kind, layout), expected, case)
