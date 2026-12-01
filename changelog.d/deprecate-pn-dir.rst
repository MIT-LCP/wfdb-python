Passing ``pn_dir`` to WFDB readers now emits a ``FutureWarning`` with an
explicit URI to use instead when one can be formed. The existing calls keep
working. Use ``physionet://`` for PhysioNet or a full HTTP URL for a custom
server.
