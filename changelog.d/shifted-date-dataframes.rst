**Build DataFrames for records dated outside 1677 to 2262**
  ``Record.to_dataframe()`` and ``iter_dataframes`` no longer fail for records
  whose sample times fall outside pandas' nanosecond range, such as shifted
  dates in de-identified datasets. Their index uses microsecond resolution,
  the same for every chunk of a record; other records keep nanosecond indexes.
