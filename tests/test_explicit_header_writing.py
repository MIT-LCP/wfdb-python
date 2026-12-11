"""Modern header writes use explicit fields instead of inherited methods."""

import numpy as np
import pytest

import wfdb
from wfdb.io import _header


def test_modern_header_write_does_not_call_header_mixin(tmp_path, monkeypatch):
    """Modern writes validate and serialize headers without writer methods."""

    def unexpected_call(*_args, **_kwargs):
        pytest.fail("called an inherited header writer")

    monkeypatch.setattr(_header.HeaderMixin, "_write_checked_header", unexpected_call)
    monkeypatch.setattr(_header.HeaderMixin, "_check_field_cohesion", unexpected_call)
    monkeypatch.setattr(_header.HeaderMixin, "_wr_header_file", unexpected_call)
    monkeypatch.setattr(_header.BaseHeaderMixin, "_write_header_lines", unexpected_call)
    wfdb.write_signals(
        tmp_path / "copy",
        np.array([[0.0], [0.1], [0.2]]),
        fs=125,
        kind="physical",
        formats="16",
        channel_names=["I"],
        units=["mV"],
    )

    assert (tmp_path / "copy.hea").exists()
