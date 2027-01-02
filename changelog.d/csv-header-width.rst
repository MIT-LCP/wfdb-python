**Reject extra CSV fields before converting signals or annotations**
  When the first data row has more fields than the header, ``csv_to_wfdb``
  and ``csv2ann`` now raise a ValueError instead of silently shifting columns.
