**Add a readable signal reader**

``read_signals`` is a shorter name for ``read_signal_values``. Both require an
explicit ``layout`` choice and return a ``SignalRead`` containing one signal
representation, logical metadata, and source segment provenance. Legacy
``rdsamp`` keeps returning its array and fields dictionary.
