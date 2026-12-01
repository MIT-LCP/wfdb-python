**List PhysioNet databases with their versions**
  ``list_databases()`` lists the databases published on PhysioNet as
  ``PublishedProject`` objects from the ``physionet`` package, with each
  database's slug, version, title, and access policy. Pass
  ``all_versions=True`` to list every version. ``get_dbs()`` keeps returning
  ``[slug, title]`` pairs. WFDB-Python now requires ``physionet`` 0.11.0 or
  newer.
