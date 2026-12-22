from wfdb.io._frame_rate import frame_rate
from wfdb.io._segment_write import write_segments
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
    sampfreq,
    signame,
    wfdbdesc,
    wfdbtime,
    write_record,
    wrsamp,
)
from wfdb.io.segment_split import TimedSegment, split_segments
from wfdb.io.segment_values import (
    SegmentData,
    SegmentedRecordData,
    SegmentedRecordMetadata,
    read_segments,
)
from wfdb.io.segment_writer import SegmentedRecordWriter
from wfdb.io.signal_values import ExpandedSignals, RecordData, UniformSignals
from wfdb.io.signal_write import write_signals
from wfdb.plot.plot import plot_all_records, plot_items, plot_wfdb
from wfdb.version import __version__


def __getattr__(name: str):
    """Explain the 6.0 replacements for removed selected-read names."""
    if name == "read_signals":
        raise AttributeError(
            "wfdb.read_signals was removed in 6.0; use wfdb.read_record instead"
        )
    if name == "SignalRead":
        raise AttributeError(
            "wfdb.SignalRead was removed in 6.0; use wfdb.RecordData instead"
        )
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
