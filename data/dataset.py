"""PyTorch Dataset, anti-leakage episode-grouped stratified splitter, scaler, and synthetic generator."""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from data.download import DEFAULT_INDUSTRIAL_TASKS
from data.temporal_index import FrameEntry, TemporalCrossModalIndex, load_visual_frame


@dataclass
class SensorStandardizer:
    """Channel-wise telemetry scaler fitted strictly on training episodes."""

    mean: np.ndarray  # shape (C, 1), float32
    std: np.ndarray   # shape (C, 1), float32

    @classmethod
    def fit(
        cls,
        index: TemporalCrossModalIndex,
        train_episode_ids: Sequence[str],
        max_points_per_episode: int = 8192,
        eps: float = 1e-6,
    ) -> "SensorStandardizer":
        chunks: List[np.ndarray] = []
        for eid in train_episode_ids:
            if eid not in index.episodes:
                continue
            sensor, _ = index._get_episode_arrays(eid)
            if sensor.shape[1] > max_points_per_episode:
                stride = max(1, sensor.shape[1] // max_points_per_episode)
                sensor = sensor[:, ::stride]
            chunks.append(sensor.astype(np.float64))
        if not chunks:
            return cls(
                mean=np.zeros((12, 1), dtype=np.float32),
                std=np.ones((12, 1), dtype=np.float32),
            )
        all_data = np.concatenate(chunks, axis=1)
        mean = all_data.mean(axis=1, keepdims=True).astype(np.float32)
        std = (all_data.std(axis=1, keepdims=True) + eps).astype(np.float32)
        return cls(mean=mean, std=std)

    def transform(self, sensor_window: np.ndarray) -> np.ndarray:
        return ((sensor_window - self.mean) / self.std).astype(np.float32, copy=False)

    def to_dict(self) -> Dict[str, List[float]]:
        return {
            "mean": self.mean.reshape(-1).tolist(),
            "std": self.std.reshape(-1).tolist(),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, List[float]]) -> "SensorStandardizer":
        mean = np.asarray(data["mean"], dtype=np.float32).reshape(-1, 1)
        std = np.asarray(data["std"], dtype=np.float32).reshape(-1, 1)
        return cls(mean=mean, std=std)


def split_episodes_grouped(
    index: TemporalCrossModalIndex,
    split_ratios: Sequence[float] = (0.70, 0.15, 0.15),
    seed: int = 42,
) -> Dict[str, List[str]]:
    """Split BotFails episodes strictly by ``episode_id`` (zero frame leakage).

    Stratifies per ``task_name`` and prefers placing at least one anomaly-containing
    episode into both ``val`` and ``test`` for each task when available.
    """
    r_train, r_val, r_test = split_ratios
    if abs((r_train + r_val + r_test) - 1.0) > 1e-4:
        raise ValueError(f"split_ratios must sum to 1.0, got {split_ratios}")

    task_to_eids: Dict[str, List[str]] = {}
    for eid, rec in index.episodes.items():
        task_to_eids.setdefault(rec.task_name, []).append(eid)

    rng = random.Random(seed)
    splits: Dict[str, List[str]] = {"train": [], "val": [], "test": []}

    for task in sorted(task_to_eids.keys()):
        eids = sorted(task_to_eids[task])
        anom_eids = [e for e in eids if index.episodes[e].has_anomaly]
        norm_eids = [e for e in eids if not index.episodes[e].has_anomaly]
        rng.shuffle(anom_eids)
        rng.shuffle(norm_eids)

        n = len(eids)
        if n == 1:
            splits["train"].extend(eids)
            continue
        if n == 2:
            pool = anom_eids + norm_eids
            splits["train"].append(pool[0])
            splits["val"].append(pool[1])
            continue

        n_val = max(1, int(round(n * r_val)))
        n_test = max(1, int(round(n * r_test)))
        if n_val + n_test >= n:
            n_val, n_test = 1, 1
        n_train = n - n_val - n_test

        # Place anomaly-bearing episodes first so val/test receive positives when possible
        pool = anom_eids + norm_eids
        val_take: List[str] = []
        test_take: List[str] = []
        train_take: List[str] = []

        # Round-robin assign anomaly episodes so every split gets coverage
        for k, e in enumerate(anom_eids):
            if k % 3 == 1 and len(val_take) < n_val:
                val_take.append(e)
            elif k % 3 == 2 and len(test_take) < n_test:
                test_take.append(e)
            elif len(train_take) < n_train:
                train_take.append(e)
            elif len(val_take) < n_val:
                val_take.append(e)
            else:
                test_take.append(e)

        # Fill remaining slots from normal-only episodes
        assigned = set(val_take) | set(test_take) | set(train_take)
        remaining = [e for e in pool if e not in assigned]
        for e in remaining:
            if len(train_take) < n_train:
                train_take.append(e)
            elif len(val_take) < n_val:
                val_take.append(e)
            else:
                test_take.append(e)

        splits["train"].extend(train_take)
        splits["val"].extend(val_take)
        splits["test"].extend(test_take)

    return {k: sorted(v) for k, v in splits.items()}


class MultimodalAnomalyDataset(Dataset):
    """PyTorch Dataset pairing BotFails RGB frames with 30 Hz 12-channel telemetry windows."""

    def __init__(
        self,
        index: TemporalCrossModalIndex,
        episode_ids: Sequence[str],
        standardizer: Optional[SensorStandardizer] = None,
        is_train: bool = False,
        sensor_aug_noise_std: float = 0.0,
        sensor_aug_scale_range: Tuple[float, float] = (1.0, 1.0),
        sensor_aug_time_mask_prob: float = 0.0,
        sensor_aug_time_mask_max_len: int = 0,
        image_aug_noise_std: float = 0.0,
        image_aug_max_shift: int = 0,
        image_aug_brightness_std: float = 0.0,
        image_aug_contrast_range: Tuple[float, float] = (1.0, 1.0),
        image_aug_cutout_prob: float = 0.0,
        image_aug_cutout_scale: Tuple[float, float] = (0.04, 0.16),
        drop_image_prob: float = 0.0,
        sensor_noise_std: float = 0.0,
        cache_images: bool = False,
        image_size: Optional[int] = 512,
        image_channels: int = 3,
        resize_mode: str = "resize",
        image_norm_mode: str = "imagenet",
        seed: int = 42,
    ) -> None:
        self.index = index
        self.episode_ids = list(episode_ids)
        self.entries: List[FrameEntry] = index.all_frame_entries(self.episode_ids)
        self.standardizer = standardizer
        self.is_train = is_train
        self.sensor_aug_noise_std = float(sensor_aug_noise_std)
        self.sensor_aug_scale_range = tuple(sensor_aug_scale_range)
        self.sensor_aug_time_mask_prob = float(sensor_aug_time_mask_prob)
        self.sensor_aug_time_mask_max_len = int(sensor_aug_time_mask_max_len)
        self.image_aug_noise_std = float(image_aug_noise_std)
        self.image_aug_max_shift = int(image_aug_max_shift)
        self.image_aug_brightness_std = float(image_aug_brightness_std)
        self.image_aug_contrast_range = tuple(image_aug_contrast_range)
        self.image_aug_cutout_prob = float(image_aug_cutout_prob)
        self.image_aug_cutout_scale = tuple(image_aug_cutout_scale)
        self.drop_image_prob = float(drop_image_prob)
        self.sensor_noise_std = float(sensor_noise_std)
        self.cache_images = bool(cache_images)
        self.image_size = None if image_size is None else int(image_size)
        self.image_channels = int(image_channels)
        self.resize_mode = str(resize_mode)
        self.image_norm_mode = str(image_norm_mode)
        self._image_cache: Dict[str, np.ndarray] = {}
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.entries)

    def _load_image(self, entry: FrameEntry) -> Tuple[np.ndarray, float]:
        if not entry.has_visual or not entry.image_path:
            sz = self.image_size or 64
            return np.zeros((self.image_channels, sz, sz), dtype=np.float32), 0.0
        abs_path = self.index.resolve_path(entry.image_path)
        if not abs_path.is_file():
            sz = self.image_size or 64
            return np.zeros((self.image_channels, sz, sz), dtype=np.float32), 0.0

        if self.cache_images:
            cached = self._image_cache.get(entry.image_path)
            if cached is None:
                cached = load_visual_frame(
                    abs_path,
                    normalize=True,
                    target_size=self.image_size,
                    resize_mode=self.resize_mode,
                    expected_channels=self.image_channels,
                    norm_mode=self.image_norm_mode,
                )
                self._image_cache[entry.image_path] = cached
            return cached.copy(), 1.0

        img = load_visual_frame(
            abs_path,
            normalize=True,
            target_size=self.image_size,
            resize_mode=self.resize_mode,
            expected_channels=self.image_channels,
            norm_mode=self.image_norm_mode,
        )
        return img, 1.0

    def __getitem__(self, idx: int) -> Dict[str, object]:
        entry = self.entries[idx]
        win, win_start, win_end, _ = self.index.get_sensor_window(
            entry.episode_id, center_t_s=entry.timestamp_s
        )
        if self.standardizer is not None:
            win = self.standardizer.transform(win)
        else:
            win = win.copy()

        img, vis_valid = self._load_image(entry)
        mask = np.array([1.0, vis_valid], dtype=np.float32)

        if self.is_train:
            lo, hi = self.sensor_aug_scale_range
            if hi > lo:
                win = win * float(self.rng.uniform(lo, hi))
            if self.sensor_aug_noise_std > 0.0:
                win = win + self.rng.normal(0.0, self.sensor_aug_noise_std, size=win.shape).astype(
                    np.float32
                )
            if (
                self.sensor_aug_time_mask_prob > 0.0
                and self.sensor_aug_time_mask_max_len > 0
                and win.shape[1] >= 2
                and self.rng.random() < self.sensor_aug_time_mask_prob
            ):
                max_len = min(self.sensor_aug_time_mask_max_len, max(1, win.shape[1] // 2))
                mask_len = int(self.rng.integers(1, max_len + 1))
                start = int(self.rng.integers(0, win.shape[1] - mask_len + 1))
                win[:, start : start + mask_len] = 0.0

            if vis_valid > 0.0:
                if self.image_aug_max_shift > 0:
                    dy = int(self.rng.integers(-self.image_aug_max_shift, self.image_aug_max_shift + 1))
                    dx = int(self.rng.integers(-self.image_aug_max_shift, self.image_aug_max_shift + 1))
                    if dy != 0 or dx != 0:
                        _, h, w = img.shape
                        shifted = np.zeros_like(img, dtype=np.float32)
                        dst_y0, dst_y1 = max(0, dy), min(h, h + dy)
                        dst_x0, dst_x1 = max(0, dx), min(w, w + dx)
                        src_y0, src_y1 = max(0, -dy), min(h, h - dy)
                        src_x0, src_x1 = max(0, -dx), min(w, w - dx)
                        if dst_y1 > dst_y0 and dst_x1 > dst_x0:
                            shifted[:, dst_y0:dst_y1, dst_x0:dst_x1] = img[
                                :, src_y0:src_y1, src_x0:src_x1
                            ]
                        img = shifted
                c_lo, c_hi = self.image_aug_contrast_range
                if c_hi > c_lo:
                    factor = float(self.rng.uniform(c_lo, c_hi))
                    ch_mean = img.mean(axis=(1, 2), keepdims=True)
                    img = ((img - ch_mean) * factor + ch_mean).astype(np.float32)
                if self.image_aug_brightness_std > 0.0:
                    offset = self.rng.normal(
                        0.0, self.image_aug_brightness_std, size=(img.shape[0], 1, 1)
                    ).astype(np.float32)
                    img = img + offset
                if self.image_aug_noise_std > 0.0:
                    img = img + self.rng.normal(
                        0.0, self.image_aug_noise_std, size=img.shape
                    ).astype(np.float32)
                if (
                    self.image_aug_cutout_prob > 0.0
                    and self.rng.random() < self.image_aug_cutout_prob
                ):
                    _, h, w = img.shape
                    s_lo, s_hi = self.image_aug_cutout_scale
                    area_ratio = float(self.rng.uniform(s_lo, s_hi))
                    aspect = float(self.rng.uniform(0.5, 2.0))
                    area = max(1.0, area_ratio * float(h * w))
                    ph = max(1, min(h, int(round(np.sqrt(area * aspect)))))
                    pw = max(1, min(w, int(round(np.sqrt(area / aspect)))))
                    y0 = int(self.rng.integers(0, max(1, h - ph + 1)))
                    x0 = int(self.rng.integers(0, max(1, w - pw + 1)))
                    img[:, y0 : y0 + ph, x0 : x0 + pw] = 0.0
        else:
            if self.sensor_noise_std > 0.0:
                win = win + self.rng.normal(0.0, self.sensor_noise_std, size=win.shape).astype(
                    np.float32
                )
            if self.drop_image_prob > 0.0 and self.rng.random() < self.drop_image_prob:
                img = np.zeros_like(img, dtype=np.float32)
                mask[1] = 0.0

        return {
            "sensor": torch.from_numpy(np.ascontiguousarray(win, dtype=np.float32)),
            "image": torch.from_numpy(np.ascontiguousarray(img, dtype=np.float32)),
            "modality_mask": torch.from_numpy(mask),
            "label": torch.tensor(entry.label_id, dtype=torch.long),
            "episode_id": entry.episode_id,
            "task_name": entry.task_name,
            "frame_index": int(entry.frame_index),
            "timestamp_s": float(entry.timestamp_s),
            "sensor_t_start": float(win_start),
            "sensor_t_end": float(win_end),
            "image_path": entry.image_path,
        }


def generate_synthetic_multimodal_dataset(
    output_dir: str | Path,
    num_episodes: int = 12,
    frames_per_episode: int = 180,
    frame_stride: int = 6,
    image_size: int = 64,
    sensor_channels: int = 12,
    sensor_fs: float = 30.0,
    include_missing_visual: bool = True,
    seed: int = 42,
) -> Path:
    """Create a tiny synthetic dataset strictly isomorphic to ``kantine/BotFails`` extracted layout."""
    root = Path(output_dir)
    extracted_root = root / "extracted"
    extracted_root.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    tasks = list(DEFAULT_INDUSTRIAL_TASKS)
    t_arr = np.arange(frames_per_episode, dtype=np.float64) / float(sensor_fs)
    stride = max(1, int(frame_stride))

    for ep_global in range(num_episodes):
        task = tasks[ep_global % len(tasks)]
        ep_idx = ep_global // len(tasks)
        short = task[:-8] if task.endswith("_anomaly") else task
        ep_id = f"{short}_ep{ep_idx:03d}"
        ep_dir = extracted_root / ep_id
        ep_dir.mkdir(parents=True, exist_ok=True)

        # Create normal-only for first episode of first task; anomaly span for the rest
        labels = np.zeros(frames_per_episode, dtype=np.int64)
        if ep_global > 0:
            s_lo = frames_per_episode // 2
            s_hi = min(frames_per_episode, s_lo + frames_per_episode // 3)
            labels[s_lo:s_hi] = 1

        sensor = np.zeros((sensor_channels, frames_per_episode), dtype=np.float32)
        for ch in range(sensor_channels):
            freq = 0.4 + 0.1 * (ch % 5)
            base = 20.0 * np.sin(2.0 * np.pi * freq * t_arr + 0.3 * ch)
            shift = 15.0 * labels.astype(np.float64) * (1.0 if ch % 2 == 0 else -0.8)
            noise = rng.normal(0.0, 1.5, size=frames_per_episode)
            sensor[ch] = (base + shift + noise).astype(np.float32)

        np.save(ep_dir / "sensor.npy", sensor)
        np.save(ep_dir / "timestamps.npy", t_arr)
        np.save(ep_dir / "labels.npy", labels)

        is_missing = include_missing_visual and ep_global == (num_episodes - 1)
        frame_indices: List[int] = list(range(0, frames_per_episode, stride))
        if not is_missing:
            frames_dir = ep_dir / "frames"
            frames_dir.mkdir(parents=True, exist_ok=True)
            for f_idx in frame_indices:
                lbl = int(labels[f_idx])
                mean_val = 90.0 if lbl == 0 else 175.0
                rgb = np.clip(
                    rng.normal(mean_val, 16.0, size=(image_size, image_size, 3)), 0, 255
                ).astype(np.uint8)
                Image.fromarray(rgb, mode="RGB").save(
                    frames_dir / f"frame_{f_idx:06d}.jpg", format="JPEG"
                )

        meta = {
            "episode_id": ep_id,
            "task_name": task,
            "episode_index": ep_idx,
            "fps": float(sensor_fs),
            "frame_stride": stride,
            "num_sensor_samples": frames_per_episode,
            "sensor_channels": sensor_channels,
            "duration_s": float(t_arr[-1] - t_arr[0]) if frames_per_episode > 1 else 0.0,
            "num_frames": 0 if is_missing else len(frame_indices),
            "num_anomaly_frames": int(sum(int(labels[i]) for i in frame_indices)),
            "camera_key": "logitech_1",
            "aux_camera_key": "",
            "num_aux_frames": 0,
            "frame_indices": [] if is_missing else frame_indices,
        }
        (ep_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    return root
