"""Data loading, download, and temporal cross-modal indexing package."""

from data.temporal_index import (
    AlignedSample,
    FrameRecord,
    TemporalCrossModalIndex,
    TimeRangeQueryResult,
    WeldRecord,
    load_thermal_frame,
)
from data.dataset import (
    LaserWeldMultimodalDataset,
    SensorStandardizer,
    generate_synthetic_weld_dataset,
    split_welds_stratified,
)

__all__ = [
    "AlignedSample",
    "FrameRecord",
    "TemporalCrossModalIndex",
    "TimeRangeQueryResult",
    "WeldRecord",
    "load_thermal_frame",
    "LaserWeldMultimodalDataset",
    "SensorStandardizer",
    "generate_synthetic_weld_dataset",
    "split_welds_stratified",
]
