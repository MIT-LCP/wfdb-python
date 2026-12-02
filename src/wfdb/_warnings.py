"""Private helpers for attributing package warnings to callers."""

import inspect
from pathlib import Path

_PACKAGE_ROOT = Path(__file__).resolve().parent


def _caller_stacklevel() -> int:
    """Return the warning stack level of the first frame outside wfdb."""
    frame = inspect.currentframe()
    stacklevel = 1
    try:
        frame = frame.f_back
        while frame is not None and Path(
            frame.f_code.co_filename
        ).resolve().is_relative_to(_PACKAGE_ROOT):
            stacklevel += 1
            frame = frame.f_back
        return stacklevel
    finally:
        del frame
