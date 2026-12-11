"""Import optional dependencies with a message that names the extra to install."""

import importlib


def import_optional(name, extra, purpose):
    """Import an optional dependency, or explain how to install it.

    Parameters
    ----------
    name : str
        The module to import, such as "matplotlib.pyplot".
    extra : str
        The extra of wfdb that installs the module's package, such as "plot".
    purpose : str
        What the module is needed for, such as "Plotting", used at the start of the
        error message.

    Returns
    -------
    module
        The imported module.

    Raises
    ------
    ImportError
        If the module's package is not installed.

    """
    package = name.partition(".")[0]
    try:
        return importlib.import_module(name)
    except ModuleNotFoundError as exc:
        # Only a missing optional package itself gets the message, not a missing
        # dependency of it or any other error raised while importing it
        if exc.name is not None and exc.name.partition(".")[0] != package:
            raise
        raise ImportError(
            f"{purpose} requires the optional package {package!r}, which is not "
            f"installed. Install it with: pip install 'wfdb[{extra}]'"
        ) from exc
