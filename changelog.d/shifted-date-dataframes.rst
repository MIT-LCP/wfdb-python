**Build DataFrames for records dated after 2262**
  ``Record.to_dataframe()`` and ``iter_dataframes`` no longer fail with
  ``OutOfBoundsDatetime`` for records whose base date is beyond pandas'
  nanosecond range, such as shifted dates in de-identified datasets. Their
  index uses microsecond resolution; other records keep nanosecond indexes.
