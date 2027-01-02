from wfdb.processing._abp import wabp_detect
from wfdb.processing._average_beats import AverageBeat, average_beats
from wfdb.processing._delay import (
    SignalDelay,
    signal_delay,
    signal_delay_record,
)
from wfdb.processing._signal_quality import (
    QualityInterval,
    SignalQuality,
    signal_quality,
)
from wfdb.processing.basic import (
    get_filter_gain,
    normalize_bound,
    resample_ann,
    resample_multichan,
    resample_sig,
    resample_singlechan,
)
from wfdb.processing.beat_comparison import BxbResult, bxb, bxb_record, sumstats
from wfdb.processing.delineate import delineate
from wfdb.processing.evaluate import (
    Comparator,
    benchmark_mitdb,
    compare_annotations,
)
from wfdb.processing.filter import sigavg
from wfdb.processing.hr import ann2rr, calc_mean_hr, calc_rr, compute_hr, rr2ann
from wfdb.processing.peaks import (
    correct_beats,
    correct_peaks,
    find_local_peaks,
    find_peaks,
)
from wfdb.processing.qrs import XQRS, gqrs_detect, xqrs_detect


def __getattr__(name):
    # Keep the legacy spelling importable, with a deprecation warning
    if name == "Comparitor":
        import warnings

        warnings.warn(
            "Comparitor is deprecated; use Comparator instead (see the migration "
            "guide). The legacy name will be removed in a future major release.",
            DeprecationWarning,
            stacklevel=2,
        )
        return Comparator
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


# Star imports keep providing the legacy name, which warns through
# __getattr__ when it is imported that way.
__all__ = [name for name in dict(globals()) if not name.startswith("_")]
__all__.append("Comparitor")
