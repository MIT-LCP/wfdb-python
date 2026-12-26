**Read .tff files with several unused channels**
  ``rdtff`` stopped at the first unused channel in the header, so it missed
  the names of the channels after it and counted any other unused channels as
  signals. The samples were then assigned to the wrong channels.
