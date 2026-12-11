**Optional dependencies for cloud access and plotting**
  ``physionet``, ``aiohttp``, and ``matplotlib`` are no longer installed with
  ``wfdb``, which now only installs what is needed to read and write local records and
  annotations. Install the ``cloud`` extra (``pip install "wfdb[cloud]"``) to read
  ``physionet://`` URIs and HTTP URLs and to download from PhysioNet, the ``plot``
  extra to plot, or the ``all`` extra to install the same packages as before. A
  function that needs a package that is not installed raises an ``ImportError`` that
  names the extra to install.
