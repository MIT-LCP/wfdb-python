"""Compatibility aliases for Record and MultiRecord internals."""

import inspect
import warnings

import pytest

import wfdb


@pytest.mark.parametrize("record_type", [wfdb.Record, wfdb.MultiRecord])
def test_internal_method_alias_warns_and_preserves_signature(record_type):
    record = record_type(fs=125)
    assert record._preprocess_header("fs") == "125"
    assert inspect.signature(record.preprocess_header) == inspect.signature(
        record._preprocess_header
    )
    with pytest.warns(
        DeprecationWarning, match=f"{record_type.__name__}.preprocess_header"
    ) as caught:
        assert record.preprocess_header("fs") == "125"
    assert caught[0].filename == __file__


@pytest.mark.parametrize(
    ("record_type", "names"),
    [
        (
            wfdb.Record,
            (
                "check_read_inputs",
                "check_field_cohesion",
                "check_sig_cohesion",
                "get_write_fields",
                "get_write_subset",
                "preprocess_header",
                "set_default",
                "wr_dat_files",
                "wr_dats",
                "wr_header_file",
                "convert_dtype",
                "calc_adc_gain_baseline",
            ),
        ),
        (
            wfdb.MultiRecord,
            (
                "check_read_inputs",
                "check_field_cohesion",
                "get_write_fields",
                "get_write_subset",
                "preprocess_header",
                "set_default",
                "wr_header_file",
                "get_sig_name",
                "get_sig_segments",
            ),
        ),
    ],
)
def test_private_method_and_compatibility_alias_exist(record_type, names):
    for name in names:
        assert hasattr(record_type, f"_{name}")
        assert hasattr(record_type, name)
        assert inspect.signature(getattr(record_type, name)) == inspect.signature(
            getattr(record_type, f"_{name}")
        )


def test_header_write_does_not_call_deprecated_aliases(tmp_path):
    record = wfdb.rdheader("sample-data/100")
    record.record_name = "copy"
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        record.wrheader(write_dir=str(tmp_path))
    assert (tmp_path / "copy.hea").exists()


@pytest.mark.parametrize("record_type", [wfdb.Record, wfdb.MultiRecord])
def test_field_validation_remains_public(record_type):
    record = record_type(fs=125)
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        record.check_field("fs")
