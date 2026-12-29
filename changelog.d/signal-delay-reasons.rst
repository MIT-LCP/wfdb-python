**Say why signal_delay reports no delay**
  ``signal_delay`` now returns a ``reasons`` array alongside the delays, so a
  window with no delay says whether there were too few beats, too few of them
  matched, the delay that fits best lies outside ``delay_range``, or another
  delay matches nearly as many beats, as with a very regular rhythm. Each
  cause calls for a different remedy, such as checking the detections or
  narrowing ``delay_range`` where the delay is known to lie in it.
