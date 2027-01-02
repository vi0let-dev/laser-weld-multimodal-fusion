"""Data loading, download, and temporal cross-modal indexing package (BotFails-Industrial)."""

from data.dataset import (
    MultimodalAnomalyDataset,
    SensorStandardizer,
    generate_synthetic_multimodal_dataset,
    split_episodes_grouped,
)
from data.download import (
    DEFAULT_HF_REPO_ID,
    DEFAULT_INDUSTRIAL_TASKS,
    download_and_prepare_botfails,
    extract_botfails_episodes,
)
from data.temporal_index import (
    ID_TO_LABEL,
    LABEL_TO_ID,
    AlignedSample,
    EpisodeRecord,
    FrameEntry,
    TemporalCrossModalIndex,
    TimeRangeQueryResult,
    load_visual_frame,
)

__all__ = [
    "DEFAULT_HF_REPO_ID",
    "DEFAULT_INDUSTRIAL_TASKS",
    "ID_TO_LABEL",
    "LABEL_TO_ID",
    "AlignedSample",
    "EpisodeRecord",
    "FrameEntry",
    "TemporalCrossModalIndex",
    "TimeRangeQueryResult",
    "load_visual_frame",
    "MultimodalAnomalyDataset",
    "SensorStandardizer",
    "generate_synthetic_multimodal_dataset",
    "split_episodes_grouped",
    "download_and_prepare_botfails",
    "extract_botfails_episodes",
]
