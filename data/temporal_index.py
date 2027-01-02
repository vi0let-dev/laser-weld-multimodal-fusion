"""Temporal cross-modal alignment index and query interface for Laser Beam Butt Welding.

Builds a fast ``bisect``-backed index mapping LWIR thermal frame timestamps
to 1000 Hz inductive displacement probe windows, strictly using the uniform
``Raw/Inductive_Probes/{001,002}/{weld_id}.csv`` recordings and handling:
- Mixed 0-based / 1-based LWIR frame numbering and variable FPS across sessions.
- Mixed TIFF radiometric encodings: Session 1 (``I;16`` raw counts) and
  Session 2 (``F`` float32 Kelvin) via affine-invariant per-frame Z-score.
- Missing LWIR welds (e.g. ``001-015-missing-data``, ``002-047-missing-data``).
- Optional physical laser-to-camera lag offset (``lag_offset_s``).
"""

from __future__ import annotations

import bisect
import csv
import json
import re
from collections import OrderedDict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

LABEL_TO_ID: Dict[str, int] = {
    "sound": 0,
    "unsound": 1,
    "beginning": 2,
}
ID_TO_LABEL: Dict[int, str] = {v: k for k, v in LABEL_TO_ID.items()}

_FRAME_NUM_RE = re.compile(r"-(\d+)\.tiff?$", re.IGNORECASE)


@dataclass
class FrameRecord:
    """Single indexed LWIR frame aligned with its sensor time window."""

    weld_id: str
    config_id: str
    frame_idx: int
    timestamp_s: float
    image_path: str  # POSIX path relative to dataset_root
    label_name: str
    label_id: int
    sensor_window_start_s: float
    sensor_window_end_s: float


@dataclass
class WeldRecord:
    """Metadata and sorted frame records for one independent weld."""

    weld_id: str
    config_id: str
    sensor_csv_path: str  # POSIX path relative to dataset_root
    duration_s: float
    sampling_rate_hz: float
    num_sensor_samples: int
    num_raw_frames: int
    frame_idx_min: Optional[int]
    frame_idx_max: Optional[int]
    effective_fps: float
    has_lwir: bool
    frames: List[FrameRecord] = field(default_factory=list)


@dataclass
class AlignedSample:
    """Cross-modal aligned query result for a single timestamp or frame."""

    weld_id: str
    query_timestamp_s: float
    sensor_window: np.ndarray  # shape (3, window_samples), float32
    sensor_window_start_s: float
    sensor_window_end_s: float
    valid_ratio: float
    modality_mask: np.ndarray  # shape (2,), [sensor_valid, visual_valid]
    frame: Optional[FrameRecord] = None
    frame_dt_s: Optional[float] = None
    image: Optional[np.ndarray] = None  # shape (1, H, W), float32 if loaded


@dataclass
class TimeRangeQueryResult:
    """Cross-modal query result for a continuous time range ``[t_start, t_end]``."""

    weld_id: str
    t_start: float
    t_end: float
    frames: List[FrameRecord]
    aligned_samples: List[AlignedSample]
    sensor_timestamps: Optional[np.ndarray] = None  # shape (N_slice,), float64
    sensor_records: Optional[np.ndarray] = None  # shape (3, N_slice), float32
    modality_mask: np.ndarray = field(
        default_factory=lambda: np.array([1.0, 0.0], dtype=np.float32)
    )


def _extract_frame_idx(filename: str) -> Optional[int]:
    match = _FRAME_NUM_RE.search(filename)
    return int(match.group(1)) if match else None


def _center_crop_square(im: Image.Image) -> Image.Image:
    w, h = im.size
    if w == h:
        return im
    side = min(w, h)
    left = (w - side) // 2
    top = (h - side) // 2
    return im.crop((left, top, left + side, top + side))


def load_thermal_frame(
    image_path: str | Path,
    normalize: bool = True,
    eps: float = 1e-6,
    target_size: Optional[int] = None,
    resize_mode: str = "resize",
    expected_channels: int = 1,
    norm_mode: str = "thermal_zscore",
) -> np.ndarray:
    """Load a visual/thermal frame as ``float32`` tensor of shape ``(C, H, W)``.

    Backward-compatible with the legacy 32x32 LWIR signature while supporting
    arbitrary ``>=1K`` single-channel thermal or 3-channel RGB imagery via
    configurable center-crop/resize and normalization mode:
    - ``"thermal_zscore"``: affine-invariant per-frame Z-score (for ``I;16`` / ``F`` LWIR).
    - ``"imagenet"``: ``[0, 1]`` scaling followed by ImageNet mean/std (for RGB).
    - ``"zero_one"``: min-safe scaling into ``[0, 1]``.
    """
    mode = str(resize_mode).strip().lower()
    nmode = str(norm_mode).strip().lower()
    exp_ch = int(expected_channels)

    with Image.open(image_path) as im:
        if mode == "center_crop":
            im = _center_crop_square(im)
        if target_size is not None:
            ts = int(target_size)
            if im.size != (ts, ts):
                im = im.resize((ts, ts), resample=Image.Resampling.BILINEAR)
        if exp_ch == 3:
            im = im.convert("RGB")
            arr = np.asarray(im, dtype=np.float32)  # (H, W, 3)
        else:
            arr = np.asarray(im, dtype=np.float32)
            if arr.ndim == 3:
                arr = arr[..., 0]
            elif arr.ndim != 2:
                raise ValueError(f"Expected 2D thermal frame at {image_path}, got shape {arr.shape}")

    if exp_ch == 3:
        if arr.ndim == 2:
            arr = np.repeat(arr[..., np.newaxis], 3, axis=-1)
        chw = np.transpose(arr, (2, 0, 1)).astype(np.float32, copy=False)  # (3, H, W)
        if normalize:
            if nmode == "imagenet":
                chw = chw / 255.0 if float(chw.max()) > 1.5 else chw
                mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
                std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)
                chw = (chw - mean) / std
            elif nmode == "zero_one":
                max_v = float(chw.max())
                chw = chw / 255.0 if max_v > 1.5 else np.clip(chw, 0.0, 1.0)
            else:  # per-frame z-score fallback
                arr64 = chw.astype(np.float64)
                mean = arr64.mean(axis=(1, 2), keepdims=True)
                std = arr64.std(axis=(1, 2), keepdims=True)
                chw = np.where(std < 1e-8, 0.0, (arr64 - mean) / (std + eps)).astype(np.float32)
        return chw.astype(np.float32, copy=False)

    # Single-channel path
    if normalize:
        if nmode == "zero_one":
            max_v = float(arr.max())
            min_v = float(arr.min())
            if max_v - min_v < 1e-8:
                arr = np.zeros_like(arr, dtype=np.float32)
            elif min_v >= 0.0 and max_v <= 255.0:
                arr = arr / 255.0
            else:
                arr = (arr - min_v) / (max_v - min_v + eps)
        elif nmode == "imagenet":
            arr = arr / 255.0 if float(arr.max()) > 1.5 else arr
            arr = (arr - 0.5) / 0.25
        else:  # thermal_zscore (default)
            arr64 = arr.astype(np.float64)
            mean = float(arr64.mean())
            std = float(arr64.std())
            if std < 1e-8:
                arr = np.zeros_like(arr, dtype=np.float32)
            else:
                arr = ((arr64 - mean) / (std + eps)).astype(np.float32)

    return arr[np.newaxis, :, :].astype(np.float32, copy=False)


load_visual_frame = load_thermal_frame


def _read_sensor_csv(csv_path: Path) -> Tuple[np.ndarray, np.ndarray]:
    """Read uniform ``Raw/Inductive_Probes`` CSV into ``(timestamps, probes)``.

    Returns:
        timestamps: ``float64`` array of shape ``(N,)`` relative to start (``t[0]``).
        probes: ``float32`` array of shape ``(3, N)`` in millimeters.
    """
    times: List[float] = []
    p1: List[float] = []
    p2: List[float] = []
    p3: List[float] = []

    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.reader(fh)
        header = next(reader, None)
        if not header or len(header) < 4:
            raise ValueError(f"Unexpected sensor CSV header in {csv_path}: {header}")
        norm_hdr = [col.strip().lower() for col in header]
        time_col = 0
        for idx, name in enumerate(norm_hdr):
            if "time" in name:
                time_col = idx
                break
        # Last 3 columns are consistently Taster/Probe 1, 2, 3 (mm)
        probe_cols = (len(header) - 3, len(header) - 2, len(header) - 1)
        for row in reader:
            if not row or len(row) < len(header):
                continue
            times.append(float(row[time_col]))
            p1.append(float(row[probe_cols[0]]))
            p2.append(float(row[probe_cols[1]]))
            p3.append(float(row[probe_cols[2]]))

    if not times:
        raise ValueError(f"Empty sensor CSV: {csv_path}")

    t_arr = np.asarray(times, dtype=np.float64)
    # Anchor weld start strictly at 0.0 s to synchronize with 24 V EtherCAT trigger
    t_arr = t_arr - t_arr[0]
    probes = np.stack(
        [
            np.asarray(p1, dtype=np.float32),
            np.asarray(p2, dtype=np.float32),
            np.asarray(p3, dtype=np.float32),
        ],
        axis=0,
    )
    return t_arr, probes


class TemporalCrossModalIndex:
    """Fast cross-modal index mapping time ranges to LWIR frames and sensor windows."""

    def __init__(
        self,
        dataset_root: str | Path,
        welds: Dict[str, WeldRecord],
        window_samples: int = 512,
        sensor_fs: float = 1000.0,
        lag_offset_s: float = 0.0,
        include_beginning: bool = False,
        max_cached_welds: Optional[int] = None,
    ) -> None:
        self.dataset_root = Path(dataset_root)
        self.welds = dict(sorted(welds.items()))
        self.window_samples = int(window_samples)
        self.sensor_fs = float(sensor_fs)
        self.lag_offset_s = float(lag_offset_s)
        self.include_beginning = bool(include_beginning)
        self.max_cached_welds: Optional[int] = (
            None if max_cached_welds is None else int(max_cached_welds)
        )

        self._sensor_cache: OrderedDict[str, Tuple[np.ndarray, np.ndarray]] = OrderedDict()
        self._frame_timestamps: Dict[str, List[float]] = {
            wid: [fr.timestamp_s for fr in w.frames] for wid, w in self.welds.items()
        }

    @classmethod
    def from_dataset_root(
        cls,
        dataset_root: str | Path,
        window_samples: int = 512,
        sensor_fs: float = 1000.0,
        lag_offset_s: float = 0.0,
        include_beginning: bool = False,
        max_cached_welds: Optional[int] = None,
    ) -> "TemporalCrossModalIndex":
        """Scan extracted ``Dataset/`` directory and build the alignment index."""
        root = Path(dataset_root)
        raw_probes_root = root / "Raw" / "Inductive_Probes"
        raw_lwir_root = root / "Raw" / "LWIR"
        labeled_root = root / "Preprocessed" / "LWIR" / "Labeled_Frames"
        labels_csv_root = root / "Preprocessed" / "LWIR" / "Labels"

        if not raw_probes_root.exists():
            raise FileNotFoundError(f"Missing sensor directory: {raw_probes_root}")

        # Map weld_id -> raw LWIR folder (handling *-missing-data folders cleanly)
        raw_lwir_dirs: Dict[str, Path] = {}
        if raw_lwir_root.exists():
            for child in sorted(raw_lwir_root.iterdir()):
                if not child.is_dir():
                    continue
                name = child.name
                wid = name.replace("-missing-data", "")
                raw_lwir_dirs[wid] = child

        half_window_s = (window_samples / 2.0) / sensor_fs
        welds: Dict[str, WeldRecord] = {}

        for cfg_dir in sorted(raw_probes_root.iterdir()):
            if not cfg_dir.is_dir():
                continue
            config_id = cfg_dir.name
            for csv_path in sorted(cfg_dir.glob("*.csv")):
                weld_id = csv_path.stem
                t_arr, _ = _read_sensor_csv(csv_path)
                num_samples = int(t_arr.shape[0])
                duration_s = float(t_arr[-1]) if num_samples > 1 else 0.0
                if num_samples > 1 and duration_s > 0.0:
                    est_fs = (num_samples - 1) / duration_s
                else:
                    est_fs = sensor_fs

                # Scan raw LWIR frame indices for exact start/end mapping
                raw_frames_map: Dict[int, Path] = {}
                lwir_dir = raw_lwir_dirs.get(weld_id)
                if lwir_dir is not None and "missing-data" not in lwir_dir.name:
                    for fp in lwir_dir.iterdir():
                        if fp.suffix.lower() not in (".tiff", ".tif"):
                            continue
                        fidx = _extract_frame_idx(fp.name)
                        if fidx is not None:
                            raw_frames_map[fidx] = fp

                has_lwir = len(raw_frames_map) > 0
                frame_idx_min = min(raw_frames_map) if has_lwir else None
                frame_idx_max = max(raw_frames_map) if has_lwir else None
                denom = max((frame_idx_max - frame_idx_min), 1) if has_lwir else 1
                effective_fps = (
                    (len(raw_frames_map) - 1) / duration_s
                    if has_lwir and len(raw_frames_map) > 1 and duration_s > 0.0
                    else 0.0
                )

                def _frame_ts(k: int) -> float:
                    if not has_lwir or frame_idx_min is None:
                        return 0.0
                    return float(((k - frame_idx_min) / denom) * duration_s)

                frames: List[FrameRecord] = []
                seen_fidx = set()
                weld_labeled_dir = labeled_root / weld_id
                if has_lwir and weld_labeled_dir.exists():
                    for lbl_dir in sorted(weld_labeled_dir.iterdir()):
                        if not lbl_dir.is_dir():
                            continue
                        label_name = lbl_dir.name.strip().lower()
                        if label_name not in LABEL_TO_ID:
                            continue
                        if label_name == "beginning" and not include_beginning:
                            continue
                        label_id = LABEL_TO_ID[label_name]
                        for img_path in sorted(lbl_dir.iterdir()):
                            if img_path.suffix.lower() not in (".tiff", ".tif"):
                                continue
                            fidx = _extract_frame_idx(img_path.name)
                            if fidx is None:
                                continue
                            ts = _frame_ts(fidx)
                            t_center = ts + lag_offset_s
                            win_start = max(0.0, t_center - half_window_s)
                            win_end = min(duration_s, t_center + half_window_s)
                            rel_img = img_path.relative_to(root).as_posix()
                            frames.append(
                                FrameRecord(
                                    weld_id=weld_id,
                                    config_id=config_id,
                                    frame_idx=fidx,
                                    timestamp_s=ts,
                                    image_path=rel_img,
                                    label_name=label_name,
                                    label_id=label_id,
                                    sensor_window_start_s=win_start,
                                    sensor_window_end_s=win_end,
                                )
                            )
                            seen_fidx.add(fidx)

                # Optionally append "Beginning" frames from Raw/LWIR via Labels CSV
                label_csv = labels_csv_root / f"{weld_id}.csv"
                if include_beginning and has_lwir and label_csv.exists():
                    with label_csv.open("r", encoding="utf-8", newline="") as fh:
                        reader = csv.DictReader(fh)
                        for row in reader:
                            lbl = (row.get("Label") or "").strip().lower()
                            if lbl != "beginning":
                                continue
                            f_str = (row.get("Frame") or "").strip()
                            if not f_str:
                                continue
                            fidx = int(float(f_str))
                            if fidx in seen_fidx or fidx not in raw_frames_map:
                                continue
                            ts = _frame_ts(fidx)
                            t_center = ts + lag_offset_s
                            win_start = max(0.0, t_center - half_window_s)
                            win_end = min(duration_s, t_center + half_window_s)
                            rel_img = raw_frames_map[fidx].relative_to(root).as_posix()
                            frames.append(
                                FrameRecord(
                                    weld_id=weld_id,
                                    config_id=config_id,
                                    frame_idx=fidx,
                                    timestamp_s=ts,
                                    image_path=rel_img,
                                    label_name="beginning",
                                    label_id=LABEL_TO_ID["beginning"],
                                    sensor_window_start_s=win_start,
                                    sensor_window_end_s=win_end,
                                )
                            )
                            seen_fidx.add(fidx)

                frames.sort(key=lambda r: (r.timestamp_s, r.frame_idx))
                rel_csv = csv_path.relative_to(root).as_posix()
                welds[weld_id] = WeldRecord(
                    weld_id=weld_id,
                    config_id=config_id,
                    sensor_csv_path=rel_csv,
                    duration_s=duration_s,
                    sampling_rate_hz=float(est_fs),
                    num_sensor_samples=num_samples,
                    num_raw_frames=len(raw_frames_map),
                    frame_idx_min=frame_idx_min,
                    frame_idx_max=frame_idx_max,
                    effective_fps=float(effective_fps),
                    has_lwir=has_lwir,
                    frames=frames,
                )

        return cls(
            dataset_root=root,
            welds=welds,
            window_samples=window_samples,
            sensor_fs=sensor_fs,
            lag_offset_s=lag_offset_s,
            include_beginning=include_beginning,
            max_cached_welds=max_cached_welds,
        )

    def _get_sensor_series(self, weld_id: str) -> Tuple[np.ndarray, np.ndarray]:
        if weld_id not in self.welds:
            raise KeyError(f"Unknown weld_id: {weld_id}")
        if weld_id in self._sensor_cache:
            self._sensor_cache.move_to_end(weld_id)
            return self._sensor_cache[weld_id]
        csv_abs = self.dataset_root / self.welds[weld_id].sensor_csv_path
        t_arr, probes = _read_sensor_csv(csv_abs)
        self._sensor_cache[weld_id] = (t_arr, probes)
        if self.max_cached_welds is not None and len(self._sensor_cache) > self.max_cached_welds:
            self._sensor_cache.popitem(last=False)
        return t_arr, probes

    def get_sensor_window(
        self,
        weld_id: str,
        center_t_s: float,
        window_samples: Optional[int] = None,
        lag_offset_s: Optional[float] = None,
    ) -> Tuple[np.ndarray, float, float, float]:
        """Extract edge-padded ``(3, window_samples)`` sensor window centered at timestamp.

        Returns ``(window, win_start_s, win_end_s, valid_ratio)``.
        """
        t_arr, probes = self._get_sensor_series(weld_id)
        w = int(self.window_samples if window_samples is None else window_samples)
        lag = self.lag_offset_s if lag_offset_s is None else float(lag_offset_s)
        n = int(t_arr.shape[0])

        t_target = float(center_t_s) + lag
        pos = int(np.searchsorted(t_arr, t_target))
        if pos <= 0:
            idx_center = 0
        elif pos >= n:
            idx_center = n - 1
        elif abs(t_arr[pos] - t_target) < abs(t_arr[pos - 1] - t_target):
            idx_center = pos
        else:
            idx_center = pos - 1

        half_left = w // 2
        half_right = w - half_left
        raw_start = idx_center - half_left
        raw_end = idx_center + half_right

        valid_start = max(0, raw_start)
        valid_end = min(n, raw_end)
        pad_left = valid_start - raw_start
        pad_right = raw_end - valid_end

        if valid_end <= valid_start:
            # Extreme out-of-range fallback: repeat boundary sample
            edge_idx = 0 if t_target < t_arr[0] else n - 1
            win = np.repeat(probes[:, edge_idx : edge_idx + 1], w, axis=1)
            return win.astype(np.float32), float(t_arr[edge_idx]), float(t_arr[edge_idx]), 0.0

        sl = probes[:, valid_start:valid_end]
        if pad_left > 0 or pad_right > 0:
            sl = np.pad(sl, ((0, 0), (pad_left, pad_right)), mode="edge")

        valid_ratio = float((valid_end - valid_start) / w)
        return (
            sl.astype(np.float32, copy=False),
            float(t_arr[valid_start]),
            float(t_arr[valid_end - 1]),
            valid_ratio,
        )

    def resolve_path(self, rel_path: str) -> Path:
        """Resolve a dataset-relative POSIX path to an absolute Path."""
        return self.dataset_root / rel_path

    def all_labeled_frames(self, weld_ids: Optional[List[str]] = None) -> List[FrameRecord]:
        """Return all indexed frames (optionally filtered to ``weld_ids``)."""
        targets = sorted(self.welds.keys()) if weld_ids is None else list(weld_ids)
        out: List[FrameRecord] = []
        for wid in targets:
            out.extend(self.welds[wid].frames)
        return out

    def query_at_timestamp(
        self,
        weld_id: str,
        timestamp_s: float,
        max_frame_dt_s: float = 0.25,
        load_image: bool = False,
        window_samples: Optional[int] = None,
        lag_offset_s: Optional[float] = None,
        normalize_image: bool = True,
        target_size: Optional[int] = None,
        resize_mode: str = "resize",
        expected_channels: int = 1,
        norm_mode: str = "thermal_zscore",
    ) -> AlignedSample:
        """Query nearest LWIR frame and aligned sensor window at ``timestamp_s``."""
        if weld_id not in self.welds:
            raise KeyError(f"Unknown weld_id: {weld_id}")
        weld = self.welds[weld_id]
        win, win_s, win_e, valid_ratio = self.get_sensor_window(
            weld_id,
            center_t_s=timestamp_s,
            window_samples=window_samples,
            lag_offset_s=lag_offset_s,
        )

        best_frame: Optional[FrameRecord] = None
        best_dt: Optional[float] = None
        if weld.has_lwir and weld.frames:
            ts_list = self._frame_timestamps[weld_id]
            pos = bisect.bisect_left(ts_list, timestamp_s)
            candidates = []
            if pos < len(ts_list):
                candidates.append(pos)
            if pos > 0:
                candidates.append(pos - 1)
            chosen = min(candidates, key=lambda idx: abs(ts_list[idx] - timestamp_s))
            dt = abs(ts_list[chosen] - timestamp_s)
            if dt <= max_frame_dt_s:
                best_frame = weld.frames[chosen]
                best_dt = float(dt)

        has_vis = best_frame is not None
        mask = np.array([1.0, 1.0 if has_vis else 0.0], dtype=np.float32)
        img_arr = None
        if has_vis and load_image and best_frame is not None:
            img_arr = load_thermal_frame(
                self.resolve_path(best_frame.image_path),
                normalize=normalize_image,
                target_size=target_size,
                resize_mode=resize_mode,
                expected_channels=expected_channels,
                norm_mode=norm_mode,
            )

        return AlignedSample(
            weld_id=weld_id,
            query_timestamp_s=float(timestamp_s),
            sensor_window=win,
            sensor_window_start_s=win_s,
            sensor_window_end_s=win_e,
            valid_ratio=valid_ratio,
            modality_mask=mask,
            frame=best_frame,
            frame_dt_s=best_dt,
            image=img_arr,
        )

    def query_by_time_range(
        self,
        weld_id: str,
        t_start: float,
        t_end: float,
        include_sensor_records: bool = True,
        load_images: bool = False,
        window_samples: Optional[int] = None,
        lag_offset_s: Optional[float] = None,
        normalize_image: bool = True,
        target_size: Optional[int] = None,
        resize_mode: str = "resize",
        expected_channels: int = 1,
        norm_mode: str = "thermal_zscore",
    ) -> TimeRangeQueryResult:
        """Query all LWIR frames, aligned sensor windows, and raw sensor records in ``[t_start, t_end]``."""
        if weld_id not in self.welds:
            raise KeyError(f"Unknown weld_id: {weld_id}")
        if t_end < t_start:
            raise ValueError(f"t_end ({t_end}) must be >= t_start ({t_start})")

        weld = self.welds[weld_id]
        ts_list = self._frame_timestamps[weld_id]
        lo = bisect.bisect_left(ts_list, t_start)
        hi = bisect.bisect_right(ts_list, t_end)
        frames = weld.frames[lo:hi]

        aligned: List[AlignedSample] = []
        for fr in frames:
            win, win_s, win_e, valid_ratio = self.get_sensor_window(
                weld_id,
                center_t_s=fr.timestamp_s,
                window_samples=window_samples,
                lag_offset_s=lag_offset_s,
            )
            img_arr = None
            if load_images:
                img_arr = load_thermal_frame(
                    self.resolve_path(fr.image_path),
                    normalize=normalize_image,
                    target_size=target_size,
                    resize_mode=resize_mode,
                    expected_channels=expected_channels,
                    norm_mode=norm_mode,
                )
            aligned.append(
                AlignedSample(
                    weld_id=weld_id,
                    query_timestamp_s=fr.timestamp_s,
                    sensor_window=win,
                    sensor_window_start_s=win_s,
                    sensor_window_end_s=win_e,
                    valid_ratio=valid_ratio,
                    modality_mask=np.array([1.0, 1.0], dtype=np.float32),
                    frame=fr,
                    frame_dt_s=0.0,
                    image=img_arr,
                )
            )

        sensor_ts = None
        sensor_slice = None
        if include_sensor_records:
            t_arr, probes = self._get_sensor_series(weld_id)
            s_lo = int(np.searchsorted(t_arr, t_start, side="left"))
            s_hi = int(np.searchsorted(t_arr, t_end, side="right"))
            sensor_ts = t_arr[s_lo:s_hi].copy()
            sensor_slice = probes[:, s_lo:s_hi].copy()

        mask = np.array([1.0, 1.0 if len(frames) > 0 else 0.0], dtype=np.float32)
        return TimeRangeQueryResult(
            weld_id=weld_id,
            t_start=float(t_start),
            t_end=float(t_end),
            frames=frames,
            aligned_samples=aligned,
            sensor_timestamps=sensor_ts,
            sensor_records=sensor_slice,
            modality_mask=mask,
        )

    def summary(self) -> Dict[str, object]:
        """Return compact summary statistics for logging and verification."""
        label_counts: Dict[str, int] = {}
        config_counts: Dict[str, int] = {}
        missing_lwir = []
        total_frames = 0
        for w in self.welds.values():
            config_counts[w.config_id] = config_counts.get(w.config_id, 0) + 1
            if not w.has_lwir:
                missing_lwir.append(w.weld_id)
            for fr in w.frames:
                label_counts[fr.label_name] = label_counts.get(fr.label_name, 0) + 1
                total_frames += 1
        return {
            "num_welds": len(self.welds),
            "num_labeled_welds": sum(1 for w in self.welds.values() if len(w.frames) > 0),
            "missing_lwir_welds": missing_lwir,
            "config_counts": config_counts,
            "total_indexed_frames": total_frames,
            "label_counts": label_counts,
            "window_samples": self.window_samples,
            "sensor_fs": self.sensor_fs,
            "lag_offset_s": self.lag_offset_s,
        }

    def save_json(self, path: str | Path) -> None:
        """Persist index metadata using strictly relative file paths."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 1,
            "window_samples": self.window_samples,
            "sensor_fs": self.sensor_fs,
            "lag_offset_s": self.lag_offset_s,
            "include_beginning": self.include_beginning,
            "welds": {wid: asdict(w) for wid, w in self.welds.items()},
        }
        with out_path.open("w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, ensure_ascii=False)

    @classmethod
    def load_json(
        cls,
        path: str | Path,
        dataset_root: str | Path,
        max_cached_welds: Optional[int] = None,
    ) -> "TemporalCrossModalIndex":
        """Restore index from JSON cache with a specified ``dataset_root``."""
        with Path(path).open("r", encoding="utf-8") as fh:
            payload = json.load(fh)
        welds: Dict[str, WeldRecord] = {}
        for wid, wd in payload["welds"].items():
            frames = [FrameRecord(**fd) for fd in wd.get("frames", [])]
            wd_copy = {k: v for k, v in wd.items() if k != "frames"}
            welds[wid] = WeldRecord(**wd_copy, frames=frames)
        return cls(
            dataset_root=dataset_root,
            welds=welds,
            window_samples=int(payload["window_samples"]),
            sensor_fs=float(payload["sensor_fs"]),
            lag_offset_s=float(payload.get("lag_offset_s", 0.0)),
            include_beginning=bool(payload.get("include_beginning", False)),
            max_cached_welds=max_cached_welds,
        )
