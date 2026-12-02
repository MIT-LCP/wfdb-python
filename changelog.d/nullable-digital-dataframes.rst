**Show missing digital samples in DataFrames**
  ``iter_dataframes(kind="digital")`` now returns pandas nullable integer
  columns with ``pd.NA`` for gaps, including across segment boundaries and
  format changes. ``Record.to_dataframe()`` uses nullable integers for digital
  values and maps attached masks or each channel's current format marker to
  ``pd.NA``.
