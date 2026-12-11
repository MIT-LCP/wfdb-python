Installation
------------

WFDB requires Python 3.11 or newer. Install the latest release from PyPI::

    pip install wfdb

This installs everything needed to read and write local records and annotations.
Some features need optional dependencies, which can be installed as extras:

``cloud``
    Read ``physionet://`` URIs and HTTP URLs, and download from PhysioNet (installs
    ``physionet`` and ``aiohttp``).
``plot``
    Plot records and annotations (installs ``matplotlib``).
``all``
    All of the above.

For example, to install WFDB with all optional dependencies, run::

    pip install "wfdb[all]"

A function that needs an optional dependency that is not installed raises an
``ImportError`` that names the extra to install. Reading from other cloud storage,
such as ``s3://`` or ``gs://``, needs the corresponding fsspec implementation (for
example ``s3fs`` or ``gcsfs``), which is not part of any extra.

To install from a checkout of the development repository, run::

    pip install .

See the `contributor guide
<https://github.com/MIT-LCP/wfdb-python/blob/main/DEVELOPING.md>`_ for development
setup and testing instructions.

FLAC files
----------

WFDB reads FLAC-compressed signal files using the ``soundfile`` package.
Platform-specific SoundFile wheels bundle ``libsndfile`` and ``libFLAC``.
Older bundled libFLAC versions can fail when seeking within some valid FLAC
files with ``Internal psf_fseek() failed``. Use SoundFile 0.13.1 or newer to
get updated bundled libraries.

If SoundFile uses a system-installed ``libsndfile`` instead, the system's
``libFLAC`` must be updated separately. This is the case on Linux systems with
glibc older than 2.28, for which SoundFile 0.13.1 has no wheel with bundled
libraries. Versions 1.4.0 through 1.4.2 have
a known seek failure; use libFLAC 1.4.3 or newer. See the reports for
`older libFLAC versions <https://github.com/MIT-LCP/wfdb-python/issues/486>`_
and `libFLAC 1.4.0--1.4.2 <https://github.com/MIT-LCP/wfdb-python/issues/488>`_.
