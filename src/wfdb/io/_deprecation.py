"""Deprecation warnings for legacy names, attributed to the caller's code.

This module imports nothing from wfdb, so any module can use it.
"""

import functools
import inspect
import os
import warnings

_package_root = os.path.dirname(os.path.dirname(__file__)) + os.sep

# Code objects of the wrappers that emit deprecation warnings. A function can
# have more than one of them, so the caller is the first frame outside them.
_warning_wrapper_codes = set()


def _external_caller(frame):
    """Return the first frame after `frame` that is not a warning wrapper."""
    caller = frame.f_back
    while caller is not None and caller.f_code in _warning_wrapper_codes:
        caller = caller.f_back
    return caller


def _is_internal_call(frame):
    """Whether a warning wrapper was called from within this package."""
    caller = _external_caller(frame)
    return caller is not None and caller.f_code.co_filename.startswith(_package_root)


def _warn_at_caller(message, category):
    """Warn with the location of the code that called the outermost wrapper."""
    # stacklevel 1 is this function, 2 the wrapper, and 3 the wrapper's caller
    stacklevel = 3
    caller = inspect.currentframe().f_back.f_back
    while caller is not None and caller.f_code in _warning_wrapper_codes:
        caller = caller.f_back
        stacklevel += 1
    warnings.warn(message, category, stacklevel=stacklevel)


def deprecated_legacy_name(old_name, new_name):
    """Warn when a legacy function is called from outside this package.

    The function keeps working. Calls made by the package itself do not warn,
    so the newer functions can still use the legacy implementations.
    """
    message = (
        f"{old_name} is deprecated; use {new_name} instead (see the migration "
        "guide). The legacy name will be removed in a future major release."
    )

    def decorate(function):
        @functools.wraps(function)
        def wrapped(*args, **kwargs):
            if not _is_internal_call(inspect.currentframe()):
                _warn_at_caller(message, DeprecationWarning)
            return function(*args, **kwargs)

        _warning_wrapper_codes.add(wrapped.__code__)
        return wrapped

    return decorate


def deprecated_internal_method(private_method):
    """Keep a former public method available while its implementation is private."""
    name = private_method.__name__.removeprefix("_")

    @functools.wraps(private_method)
    def alias(self, *args, **kwargs):
        if not _is_internal_call(inspect.currentframe()):
            _warn_at_caller(
                f"{type(self).__name__}.{name} is an internal helper and is "
                "deprecated; it will be removed in a future major release.",
                DeprecationWarning,
            )
        return getattr(self, private_method.__name__)(*args, **kwargs)

    alias.__name__ = name
    alias.__qualname__ = private_method.__qualname__.replace("._", ".", 1)
    alias.__doc__ = f"Deprecated alias for ``{private_method.__name__}``."
    _warning_wrapper_codes.add(alias.__code__)
    return alias
