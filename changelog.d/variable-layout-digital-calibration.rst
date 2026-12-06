**Changed:** Modern combined digital reads of variable-layout multi-segment
records now return values rescaled to the layout header's gain and baseline,
using WFDB's round-half-up rule. Missing samples remain masked. Reads warn
when rescaling loses precision and raise if a result cannot fit the requested
digital resolution. Legacy ``rdrecord(..., physical=False, m2s=True)`` still rejects
conflicting calibrations, now with a descriptive ``ValueError``.
