**Add a readable signal reader**

``read_signals`` replaces the provisional ``read_signal_values`` name added
in 5.10.0. It requires an explicit ``layout`` choice and returns a
``SignalRead`` containing one signal representation, logical metadata, and
source segment provenance. ``read_signal_values`` remains as a deprecated
alias for now. Legacy ``rdsamp`` keeps returning its array and fields
dictionary.
