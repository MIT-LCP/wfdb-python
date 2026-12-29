**Speed up signal_delay on long recordings**
  ``signal_delay`` now finds window boundaries in the sorted beat times instead
  of scanning both recordings for every window. It also builds the candidate
  pairs without allocating a separate array for each beat.
