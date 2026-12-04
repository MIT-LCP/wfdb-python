import warnings
from typing import TYPE_CHECKING

from wfdb.io.annotation import (
    Annotation,
    merge_annotations,
    mrgann,
    rdann,
    read_annotations,
    show_ann_classes,
    show_ann_labels,
    show_annotation_classes,
    show_annotation_labels,
    wrann,
    write_annotations,
)
from wfdb.io.check import CheckIssue, check_dataset, check_record
from wfdb.io.datasource import (
    DataSource,
    DataSourceType,
    add_data_source,
    remove_data_source,
    reset_data_sources,
    show_data_sources,
)
from wfdb.io.download import (
    dl_files,
    get_dbs,
    get_record_list,
    list_databases,
    list_records,
    set_db_index_url,
)
from wfdb.io.headers import (
    MultiSegmentHeader,
    MultiSegmentHeaderBundle,
    SegmentReference,
    SignalHeader,
    SingleSegmentHeader,
)
from wfdb.io.locations import find_record, wfdb_search_path
from wfdb.io.metadata import (
    ChannelMetadata,
    LogicalSignalMetadata,
    RecordMetadata,
    SignalStorageMetadata,
)
from wfdb.io.record import (
    MultiRecord,
    Record,
    SegmentView,
    SourceSegment,
    SourceSelection,
    dl_database,
    download_records,
    iter_dataframes,
    rdheader,
    rdrecord,
    rdsamp,
    read_channel_header,
    read_header,
    read_multi_segment_headers,
    read_record,
    read_signals,
    sampfreq,
    signame,
    wfdbdesc,
    wfdbtime,
    write_record,
    wrsamp,
)
from wfdb.io.segment_values import SegmentData, SegmentedRecordData, read_segments
from wfdb.io.signal_values import ExpandedSignals, RecordData, UniformSignals
from wfdb.io.signal_write import write_signals
from wfdb.plot.plot import plot_all_records, plot_items, plot_wfdb
from wfdb.version import __version__

if TYPE_CHECKING:
    SignalRead = RecordData


def __getattr__(name: str):
    """Warn when the historical name for a loaded record is requested."""
    if name == "SignalRead":
        warnings.warn(
            "wfdb.SignalRead is deprecated; use wfdb.RecordData instead (see "
            "the migration guide). The legacy name will be removed in a "
            "future major release.",
            DeprecationWarning,
            stacklevel=2,
        )
        return RecordData
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
