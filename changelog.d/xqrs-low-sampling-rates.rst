**Stop XQRS from counting T waves as beats at low sampling frequencies**
  The wavelet that ``XQRS`` and ``xqrs_detect`` use to pick out QRS complexes
  had a fixed width in samples. Below 250 Hz it was too wide in time and let
  T waves through, so some 100 to 128 Hz ECGs got about twice as many beats as
  they should. The width is now 16 ms at these frequencies. Some wide
  ventricular beats that were detected before can now be missed. Detected beats
  do not change at 250 Hz and above.
