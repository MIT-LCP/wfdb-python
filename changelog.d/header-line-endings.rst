**Write header files with the same line endings on every platform**
  Header files written to a folder now end each line with ``\n`` on Windows
  too, matching headers written into ``.wfdb`` archives and on other
  platforms. Previously they used ``\r\n`` on Windows. Both endings are still
  accepted when reading.
