**Add a readable signal reader**

``read_signal_values``, which was available only in 5.10.0, has been renamed
to ``read_signals``. It requires an explicit ``layout`` choice and returns a
``SignalRead`` containing one signal representation, logical metadata, and
source segment provenance. Legacy ``rdsamp`` keeps returning its array and
fields dictionary.
