"""Temporal cross-modal alignment index and query interface for Nonastreda.

Maps high-resolution RGB tool/chip inspection images (``3100x1000`` / ``1024x1024``)
to 1000 Hz 3-axis cutting force time-series windows (``sensors/{sample_id}.npy``),
handling:
- Configurable resizing/center-cropping and normalization for ``>=1K`` imagery.
- Fast LRU/full in-memory caching of per-sample cutting force arrays.
- Optional missing-visual degradation (``modality_mask=[1.0, 0.0]``).
- Optional physical sensor-to-camera lag offset (``lag_offset_s``).
"""

from __future__ import annotations

import csv
import json
import re
from collections import OrderedDict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

LABEL_TO_ID: Dict[str, int] = {
    "sharp": 0,
    "used": 1,
    "dulled": 2,
}
ID_TO_LABEL: Dict[int, str] = {v: k for k, v in LABEL_TO_ID.items()}

_SAMPLE_ID_RE = re.compile(r"^T(\d+)R(\d+)B(\d+)$", re.IGNORECASE)


@dataclass
class SampleRecord:
    """Metadata for one indexed Nonastreda tool-blade inspection sample."""

    sample_id: str
    tool_id: str
    run_id: str
    blade_id: str
    sensor_npy_path: str  # POSIX path relative to dataset_root
    image_path: str       # POSIX path relative to dataset_root ("" if missing)
    aux_image_path: str   # optional auxiliary image (e.g. work/*.png)
    duration_s: float
    sampling_rate_hz: float
    num_sensor_samples: int
    label_name: str
    label_id: int
    has_visual: bool


@dataclass
class AlignedSample:
    """Cross-modal aligned query result for a single timestamp."""

    sample_id: str
    query_timestamp_s: float
    sensor_window: np.ndarray  # shape (3, window_samples), float32
    sensor_window_start_s: float
    sensor_window_end_s: float
    valid_ratio: float
    modality_mask: np.ndarray  # shape (2,), [sensor_valid, visual_valid]
    record: Optional[SampleRecord] = None
    image: Optional[np.ndarray] = None  # shape (C, H, W), float32 if loaded


@dataclass
class TimeRangeQueryResult:
    """Cross-modal query result for a continuous time range ``[t_start, t_end]``."""

    sample_id: str
    t_start: float
    t_end: float
    step_s: float
    record: SampleRecord
    aligned_samples: List[AlignedSample]
    sensor_timestamps: Optional[np.ndarray] = None  # shape (N_slice,), float64
    sensor_records: Optional[np.ndarray] = None     # shape (3, N_slice), float32
    modality_mask: np.ndarray = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.modality_mask is None:
            self.modality_mask = np.array(
                [1.0, 1.0 if self.record.has_visual else 0.0], dtype=np.float32
            )


def _parse_sample_ids(sample_id: str) -> Tuple[str, str, str]:
    m = _SAMPLE_ID_RE.match(sample_id.strip())
    if m:
        return f"T{int(m.group(1))}", f"R{int(m.group(2))}", f"B{int(m.group(3))}"
    return sample_id.split("R")[0] if "R" in sample_id else sample_id, "R0", "B0"


def _center_crop_square(im: Image.Image) -> Image.Image:
    w, h = im.size
    if w == h:
        return im
    side = min(w, h)
    left = (w - side) // 2
    top = (h - side) // 2
    return im.crop((left, top, left + side, top + side))


def load_visual_frame(
    image_path: str | Path,
    normalize: bool = True,
    eps: float = 1e-6,
    target_size: Optional[int] = None,
    resize_mode: str = "resize",
    expected_channels: int = 3,
    norm_mode: str = "imagenet",
) -> np.ndarray:
    """Load an RGB or single-channel frame as ``float32`` tensor of shape ``(C, H, W)``.

    Supports arbitrary ``>=1K`` input resolutions via configurable resize or
    center-crop and three normalization modes:
    - ``"imagenet"``: ``[0, 1]`` scaling followed by ImageNet mean/std (default for RGB).
    - ``"zero_one"``: safe scaling into ``[0, 1]``.
    - ``"zscore"`` (or ``"thermal_zscore"``): per-frame affine-invariant Z-score.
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
                raise ValueError(f"Expected 2D image at {image_path}, got shape {arr.shape}")

    if exp_ch == 3:
        if arr.ndim == 2:
            arr = np.repeat(arr[..., np.newaxis], 3, axis=-1)
        chw = np.transpose(arr, (2, 0, 1)).astype(np.float32, copy=False)
        if normalize:
            if nmode == "imagenet":
                chw = chw / 255.0 if float(chw.max()) > 1.5 else chw
                mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
                std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)
                chw = (chw - mean) / std
            elif nmode == "zero_one":
                chw = chw / 255.0 if float(chw.max()) > 1.5 else np.clip(chw, 0.0, 1.0)
            else:
                arr64 = chw.astype(np.float64)
                mean = arr64.mean(axis=(1, 2), keepdims=True)
                std = arr64.std(axis=(1, 2), keepdims=True)
                chw = np.where(std < 1e-8, 0.0, (arr64 - mean) / (std + eps)).astype(np.float32)
        return chw.astype(np.float32, copy=False)

    # Single-channel path (e.g. auxiliary grayscale workpiece or thermal frame)
    if normalize:
        if nmode == "zero_one":
            min_v, max_v = float(arr.min()), float(arr.max())
            if max_v - min_v < 1e-8:
                arr = np.zeros_like(arr, dtype=np.float32)
            elif min_v >= 0.0 and max_v <= 255.0:
                arr = arr / 255.0
            else:
                arr = (arr - min_v) / (max_v - min_v + eps)
        elif nmode == "imagenet":
            arr = arr / 255.0 if float(arr.max()) > 1.5 else arr
            arr = (arr - 0.5) / 0.25
        else:
            arr64 = arr.astype(np.float64)
            mean = float(arr64.mean())
            std = float(arr64.std())
            arr = np.zeros_like(arr, dtype=np.float32) if std < 1e-8 else (
                (arr64 - mean) / (std + eps)
            ).astype(np.float32)

    return arr[np.newaxis, :, :].astype(np.float32, copy=False)


def _read_sensor_array(path: Path) -> np.ndarray:
    """Load a ``(3, N)`` float32 sensor array from ``.npy`` or ``.csv``."""
    if path.suffix.lower() == ".npy":
        arr = np.load(path)
        if arr.ndim == 2 and arr.shape[0] != 3 and arr.shape[1] == 3:
            arr = arr.T
        if arr.ndim != 2 or arr.shape[0] != 3:
            raise ValueError(f"Expected (3, N) sensor array in {path}, got {arr.shape}")
        return np.ascontiguousarray(arr, dtype=np.float32)

    rows: List[List[float]] = []
    with path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.reader(fh)
        next(reader, None)
        for row in reader:
            if len(row) >= 3:
                rows.append([float(row[-3]), float(row[-2]), float(row[-1])])
    if not rows:
        raise ValueError(f"Empty sensor CSV: {path}")
    return np.asarray(rows, dtype=np.float32).T


class TemporalCrossModalIndex:
    """Cross-modal index mapping Nonastreda high-res images to 1 kHz force windows."""

    def __init__(
        self,
        dataset_root: str | Path,
        samples: Dict[str, SampleRecord],
        window_samples: int = 512,
        sensor_fs: float = 1000.0,
        lag_offset_s: float = 0.0,
        visual_modality: str = "tool",
        max_cached_samples: Optional[int] = None,
    ) -> None:
        self.dataset_root = Path(dataset_root)
        self.samples = dict(sorted(samples.items()))
        self.window_samples = int(window_samples)
        self.sensor_fs = float(sensor_fs)
        self.lag_offset_s = float(lag_offset_s)
        self.visual_modality = str(visual_modality)
        self.max_cached_samples: Optional[int] = (
            None if max_cached_samples is None else int(max_cached_samples)
        )
        self._sensor_cache: OrderedDict[str, np.ndarray] = OrderedDict()

    @classmethod
    def from_dataset_root(
        cls,
        dataset_root: str | Path,
        window_samples: int = 512,
        sensor_fs: float = 1000.0,
        lag_offset_s: float = 0.0,
        visual_modality: str = "tool",
        max_cached_samples: Optional[int] = None,
    ) -> "TemporalCrossModalIndex":
        """Scan extracted Nonastreda directory (``metadata.csv`` + ``sensors/``)."""
        root = Path(dataset_root)
        meta_path = root / "metadata.csv"
        sensors_dir = root / "sensors"
        if not meta_path.is_file():
            raise FileNotFoundError(f"Missing metadata.csv at: {meta_path}")
        if not sensors_dir.is_dir():
            raise FileNotFoundError(f"Missing extracted sensors directory: {sensors_dir}")

        modality = str(visual_modality).strip().lower()
        img_col = "chip_file_name" if modality == "chip" else "tool_file_name"

        samples: Dict[str, SampleRecord] = {}
        with meta_path.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                sample_id = (row.get("sample_id") or "").strip()
                if not sample_id:
                    continue
                label_name = (row.get("image_label") or "").strip().lower()
                if label_name not in LABEL_TO_ID:
                    continue
                label_id = LABEL_TO_ID[label_name]

                npy_path = sensors_dir / f"{sample_id}.npy"
                csv_path = sensors_dir / f"{sample_id}.csv"
                if npy_path.is_file():
                    s_file = npy_path
                elif csv_path.is_file():
                    s_file = csv_path
                else:
                    continue

                arr = _read_sensor_array(s_file)
                n_samples = int(arr.shape[1])
                duration_s = float((n_samples - 1) / sensor_fs) if n_samples > 1 else 0.0

                rel_img = (row.get(img_col) or "").strip()
                has_visual = bool(rel_img) and (root / rel_img).is_file()
                if not has_visual:
                    rel_img = ""

                rel_aux = (row.get("work_file_name") or "").strip()
                if not (rel_aux and (root / rel_aux).is_file()):
                    rel_aux = ""

                tool_id, run_id, blade_id = _parse_sample_ids(sample_id)
                samples[sample_id] = SampleRecord(
                    sample_id=sample_id,
                    tool_id=tool_id,
                    run_id=run_id,
                    blade_id=blade_id,
                    sensor_npy_path=s_file.relative_to(root).as_posix(),
                    image_path=rel_img,
                    aux_image_path=rel_aux,
                    duration_s=duration_s,
                    sampling_rate_hz=float(sensor_fs),
                    num_sensor_samples=n_samples,
                    label_name=label_name,
                    label_id=label_id,
                    has_visual=has_visual,
                )

        return cls(
            dataset_root=root,
            samples=samples,
            window_samples=window_samples,
            sensor_fs=sensor_fs,
            lag_offset_s=lag_offset_s,
            visual_modality=modality,
            max_cached_samples=max_cached_samples,
        )

    def _get_sensor_series(self, sample_id: str) -> np.ndarray:
        if sample_id not in self.samples:
            raise KeyError(f"Unknown sample_id: {sample_id}")
        if sample_id in self._sensor_cache:
            self._sensor_cache.move_to_end(sample_id)
            return self._sensor_cache[sample_id]
        abs_path = self.dataset_root / self.samples[sample_id].sensor_npy_path
        arr = _read_sensor_array(abs_path)
        self._sensor_cache[sample_id] = arr
        if self.max_cached_samples is not None and len(self._sensor_cache) > self.max_cached_samples:
            self._sensor_cache.popitem(last=False)
        return arr

    def get_sensor_window(
        self,
        sample_id: str,
        center_t_s: float,
        window_samples: Optional[int] = None,
        lag_offset_s: Optional[float] = None,
    ) -> Tuple[np.ndarray, float, float, float]:
        """Extract edge-padded ``(3, window_samples)`` force window centered at ``center_t_s``."""
        forces = self._get_sensor_series(sample_id)
        fs = self.samples[sample_id].sampling_rate_hz
        w = int(self.window_samples if window_samples is None else window_samples)
        lag = self.lag_offset_s if lag_offset_s is None else float(lag_offset_s)
        n = int(forces.shape[1])

        t_target = float(center_t_s) + lag
        idx_center = int(round(t_target * fs))
        idx_center = max(0, min(n - 1, idx_center))

        half_left = w // 2
        half_right = w - half_left
        raw_start = idx_center - half_left
        raw_end = idx_center + half_right

        valid_start = max(0, raw_start)
        valid_end = min(n, raw_end)
        pad_left = valid_start - raw_start
        pad_right = raw_end - valid_end

        if valid_end <= valid_start:
            edge_idx = 0 if idx_center == 0 else n - 1
            win = np.repeat(forces[:, edge_idx : edge_idx + 1], w, axis=1)
            t_edge = float(edge_idx / fs)
            return win.astype(np.float32), t_edge, t_edge, 0.0

        sl = forces[:, valid_start:valid_end]
        if pad_left > 0 or pad_right > 0:
            sl = np.pad(sl, ((0, 0), (pad_left, pad_right)), mode="edge")

        valid_ratio = float((valid_end - valid_start) / w)
        return (
            sl.astype(np.float32, copy=False),
            float(valid_start / fs),
            float((valid_end - 1) / fs),
            valid_ratio,
        )

    def resolve_path(self, rel_path: str) -> Path:
        return self.dataset_root / rel_path

    def all_records(self, sample_ids: Optional[List[str]] = None) -> List[SampleRecord]:
        targets = sorted(self.samples.keys()) if sample_ids is None else list(sample_ids)
        return [self.samples[sid] for sid in targets if sid in self.samples]

    def query_at_timestamp(
        self,
        sample_id: str,
        timestamp_s: float,
        load_image: bool = False,
        drop_image: bool = False,
        window_samples: Optional[int] = None,
        lag_offset_s: Optional[float] = None,
        normalize_image: bool = True,
        target_size: Optional[int] = None,
        resize_mode: str = "resize",
        expected_channels: int = 3,
        norm_mode: str = "imagenet",
    ) -> AlignedSample:
        """Query the cutting-force window and paired high-res image at ``timestamp_s``."""
        if sample_id not in self.samples:
            raise KeyError(f"Unknown sample_id: {sample_id}")
        rec = self.samples[sample_id]
        win, win_s, win_e, valid_ratio = self.get_sensor_window(
            sample_id,
            center_t_s=timestamp_s,
            window_samples=window_samples,
            lag_offset_s=lag_offset_s,
        )

        has_vis = rec.has_visual and (not drop_image) and bool(rec.image_path)
        mask = np.array([1.0, 1.0 if has_vis else 0.0], dtype=np.float32)
        img_arr = None
        if has_vis and load_image:
            img_arr = load_visual_frame(
                self.resolve_path(rec.image_path),
                normalize=normalize_image,
                target_size=target_size,
                resize_mode=resize_mode,
                expected_channels=expected_channels,
                norm_mode=norm_mode,
            )

        return AlignedSample(
            sample_id=sample_id,
            query_timestamp_s=float(timestamp_s),
            sensor_window=win,
            sensor_window_start_s=win_s,
            sensor_window_end_s=win_e,
            valid_ratio=valid_ratio,
            modality_mask=mask,
            record=rec,
            image=img_arr,
        )

    def query_by_time_range(
        self,
        sample_id: str,
        t_start: float,
        t_end: float,
        step_s: float = 0.5,
        include_sensor_records: bool = True,
        load_images: bool = False,
        drop_image: bool = False,
        window_samples: Optional[int] = None,
        lag_offset_s: Optional[float] = None,
        normalize_image: bool = True,
        target_size: Optional[int] = None,
        resize_mode: str = "resize",
        expected_channels: int = 3,
        norm_mode: str = "imagenet",
    ) -> TimeRangeQueryResult:
        """Query aligned force windows and paired high-res image across ``[t_start, t_end]``."""
        if sample_id not in self.samples:
            raise KeyError(f"Unknown sample_id: {sample_id}")
        if t_end < t_start:
            raise ValueError(f"t_end ({t_end}) must be >= t_start ({t_start})")
        if step_s <= 0.0:
            raise ValueError(f"step_s must be > 0, got {step_s}")

        rec = self.samples[sample_id]
        t_start_c = max(0.0, float(t_start))
        t_end_c = min(rec.duration_s, float(t_end))
        query_times = np.arange(t_start_c, t_end_c + 1e-9, float(step_s), dtype=np.float64)
        if query_times.size == 0:
            query_times = np.array([t_start_c], dtype=np.float64)

        has_vis = rec.has_visual and (not drop_image) and bool(rec.image_path)
        cached_img = None
        if has_vis and load_images:
            cached_img = load_visual_frame(
                self.resolve_path(rec.image_path),
                normalize=normalize_image,
                target_size=target_size,
                resize_mode=resize_mode,
                expected_channels=expected_channels,
                norm_mode=norm_mode,
            )

        aligned: List[AlignedSample] = []
        mask = np.array([1.0, 1.0 if has_vis else 0.0], dtype=np.float32)
        for ts in query_times:
            win, win_s, win_e, valid_ratio = self.get_sensor_window(
                sample_id,
                center_t_s=float(ts),
                window_samples=window_samples,
                lag_offset_s=lag_offset_s,
            )
            aligned.append(
                AlignedSample(
                    sample_id=sample_id,
                    query_timestamp_s=float(ts),
                    sensor_window=win,
                    sensor_window_start_s=win_s,
                    sensor_window_end_s=win_e,
                    valid_ratio=valid_ratio,
                    modality_mask=mask.copy(),
                    record=rec,
                    image=cached_img,
                )
            )

        sensor_ts = None
        sensor_slice = None
        if include_sensor_records:
            forces = self._get_sensor_series(sample_id)
            fs = rec.sampling_rate_hz
            s_lo = max(0, int(np.floor(t_start_c * fs)))
            s_hi = min(forces.shape[1], int(np.ceil(t_end_c * fs)) + 1)
            sensor_ts = np.arange(s_lo, s_hi, dtype=np.float64) / fs
            sensor_slice = forces[:, s_lo:s_hi].copy()

        return TimeRangeQueryResult(
            sample_id=sample_id,
            t_start=t_start_c,
            t_end=t_end_c,
            step_s=float(step_s),
            record=rec,
            aligned_samples=aligned,
            sensor_timestamps=sensor_ts,
            sensor_records=sensor_slice,
            modality_mask=mask,
        )

    def summary(self) -> Dict[str, object]:
        """Return compact summary statistics for logging and verification."""
        label_counts: Dict[str, int] = {}
        tools = set()
        missing_visual = []
        for rec in self.samples.values():
            tools.add(rec.tool_id)
            label_counts[rec.label_name] = label_counts.get(rec.label_name, 0) + 1
            if not rec.has_visual:
                missing_visual.append(rec.sample_id)
        return {
            "dataset": "hubtru/nonastreda",
            "visual_modality": self.visual_modality,
            "num_samples": len(self.samples),
            "num_tools": len(tools),
            "tool_ids": sorted(tools),
            "missing_visual_samples": missing_visual,
            "label_counts": label_counts,
            "window_samples": self.window_samples,
            "sensor_fs": self.sensor_fs,
            "lag_offset_s": self.lag_offset_s,
        }

    def save_json(self, path: str | Path) -> None:
        """Persist index metadata using strictly relative paths."""
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 2,
            "dataset": "hubtru/nonastreda",
            "visual_modality": self.visual_modality,
            "window_samples": self.window_samples,
            "sensor_fs": self.sensor_fs,
            "lag_offset_s": self.lag_offset_s,
            "samples": {sid: asdict(rec) for sid, rec in self.samples.items()},
        }
        with out_path.open("w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, ensure_ascii=False)

    @classmethod
    def load_json(
        cls,
        path: str | Path,
        dataset_root: str | Path,
        max_cached_samples: Optional[int] = None,
    ) -> "TemporalCrossModalIndex":
        """Restore index from JSON cache with a specified ``dataset_root``."""
        with Path(path).open("r", encoding="utf-8") as fh:
            payload = json.load(fh)
        samples = {sid: SampleRecord(**sd) for sid, sd in payload["samples"].items()}
        return cls(
            dataset_root=dataset_root,
            samples=samples,
            window_samples=int(payload["window_samples"]),
            sensor_fs=float(payload["sensor_fs"]),
            lag_offset_s=float(payload.get("lag_offset_s", 0.0)),
            visual_modality=str(payload.get("visual_modality", "tool")),
            max_cached_samples=max_cached_samples,
        )
