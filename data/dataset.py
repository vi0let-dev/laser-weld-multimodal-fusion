"""PyTorch Dataset, anti-leakage tool-grouped splitter, scaler, and synthetic generator."""

from __future__ import annotations

import csv
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from data.temporal_index import SampleRecord, TemporalCrossModalIndex, load_visual_frame


@dataclass
class SensorStandardizer:
    """Channel-wise cutting force scaler fitted strictly on training tools."""

    mean: np.ndarray  # shape (3, 1), float32
    std: np.ndarray   # shape (3, 1), float32

    @classmethod
    def fit(
        cls,
        index: TemporalCrossModalIndex,
        train_sample_ids: Sequence[str],
        max_points_per_sample: int = 8192,
        eps: float = 1e-6,
    ) -> "SensorStandardizer":
        chunks: List[np.ndarray] = []
        for sid in train_sample_ids:
            if sid not in index.samples:
                continue
            forces = index._get_sensor_series(sid)
            if forces.shape[1] > max_points_per_sample:
                stride = max(1, forces.shape[1] // max_points_per_sample)
                forces = forces[:, ::stride]
            chunks.append(forces.astype(np.float64))
        if not chunks:
            return cls(
                mean=np.zeros((3, 1), dtype=np.float32),
                std=np.ones((3, 1), dtype=np.float32),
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
        return cls(
            mean=np.asarray(data["mean"], dtype=np.float32).reshape(3, 1),
            std=np.asarray(data["std"], dtype=np.float32).reshape(3, 1),
        )


def split_tools_grouped(
    index: TemporalCrossModalIndex,
    split_ratios: Sequence[float] = (0.60, 0.20, 0.20),
    seed: int = 42,
) -> Dict[str, List[str]]:
    """Split Nonastreda samples strictly by ``tool_id`` (zero tool leakage across splits).

    Matches the recommended leave-tool-out protocol from the Nonastreda descriptor:
    default ``60% / 20% / 20%`` yields 6 train / 2 val / 2 test tools across ``T1..T10``.
    """
    r_train, r_val, r_test = split_ratios
    if abs((r_train + r_val + r_test) - 1.0) > 1e-4:
        raise ValueError(f"split_ratios must sum to 1.0, got {split_ratios}")

    tool_to_sids: Dict[str, List[str]] = {}
    for sid, rec in index.samples.items():
        tool_to_sids.setdefault(rec.tool_id, []).append(sid)

    tools = sorted(tool_to_sids.keys())
    rng = random.Random(seed)
    rng.shuffle(tools)

    n = len(tools)
    if n == 1:
        t_train, t_val, t_test = tools, [], []
    elif n == 2:
        t_train, t_val, t_test = [tools[0]], [tools[1]], []
    else:
        n_val = max(1, int(round(n * r_val)))
        n_test = max(1, int(round(n * r_test)))
        if n_val + n_test >= n:
            n_val, n_test = 1, 1
        n_train = n - n_val - n_test
        t_train = sorted(tools[:n_train])
        t_val = sorted(tools[n_train : n_train + n_val])
        t_test = sorted(tools[n_train + n_val :])

    def _collect(tool_list: List[str]) -> List[str]:
        sids: List[str] = []
        for t in tool_list:
            sids.extend(sorted(tool_to_sids[t]))
        return sorted(sids)

    return {
        "train": _collect(t_train),
        "val": _collect(t_val),
        "test": _collect(t_test),
    }


class MultimodalToolWearDataset(Dataset):
    """PyTorch Dataset pairing high-res RGB images with 1 kHz 3-axis force windows."""

    def __init__(
        self,
        index: TemporalCrossModalIndex,
        sample_ids: Sequence[str],
        standardizer: Optional[SensorStandardizer] = None,
        is_train: bool = False,
        windows_per_sample: int = 1,
        sensor_aug_noise_std: float = 0.0,
        sensor_aug_scale_range: Tuple[float, float] = (1.0, 1.0),
        image_aug_noise_std: float = 0.0,
        image_aug_max_shift: int = 0,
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
        self.sample_ids = list(sample_ids)
        self.records: List[SampleRecord] = index.all_records(self.sample_ids)
        self.standardizer = standardizer
        self.is_train = is_train
        self.windows_per_sample = max(1, int(windows_per_sample)) if is_train else 1
        self.sensor_aug_noise_std = float(sensor_aug_noise_std)
        self.sensor_aug_scale_range = tuple(sensor_aug_scale_range)
        self.image_aug_noise_std = float(image_aug_noise_std)
        self.image_aug_max_shift = int(image_aug_max_shift)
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
        return len(self.records) * self.windows_per_sample

    def _load_image(self, rec: SampleRecord) -> Tuple[np.ndarray, float]:
        if not rec.has_visual or not rec.image_path:
            sz = self.image_size or 64
            return np.zeros((self.image_channels, sz, sz), dtype=np.float32), 0.0
        if self.cache_images:
            cached = self._image_cache.get(rec.image_path)
            if cached is None:
                cached = load_visual_frame(
                    self.index.resolve_path(rec.image_path),
                    normalize=True,
                    target_size=self.image_size,
                    resize_mode=self.resize_mode,
                    expected_channels=self.image_channels,
                    norm_mode=self.image_norm_mode,
                )
                self._image_cache[rec.image_path] = cached
            return cached.copy(), 1.0
        img = load_visual_frame(
            self.index.resolve_path(rec.image_path),
            normalize=True,
            target_size=self.image_size,
            resize_mode=self.resize_mode,
            expected_channels=self.image_channels,
            norm_mode=self.image_norm_mode,
        )
        return img, 1.0

    def __getitem__(self, idx: int) -> Dict[str, object]:
        rec = self.records[idx % len(self.records)]
        if self.is_train and rec.duration_s > 0.0:
            center_t = float(self.rng.uniform(0.0, rec.duration_s))
        else:
            center_t = float(rec.duration_s * 0.5)

        win, win_start, win_end, _ = self.index.get_sensor_window(
            rec.sample_id, center_t_s=center_t
        )
        if self.standardizer is not None:
            win = self.standardizer.transform(win)
        else:
            win = win.copy()

        img, vis_valid = self._load_image(rec)
        mask = np.array([1.0, vis_valid], dtype=np.float32)

        if self.is_train:
            lo, hi = self.sensor_aug_scale_range
            if hi > lo:
                win = win * float(self.rng.uniform(lo, hi))
            if self.sensor_aug_noise_std > 0.0:
                win = win + self.rng.normal(0.0, self.sensor_aug_noise_std, size=win.shape).astype(
                    np.float32
                )
            if vis_valid > 0.0:
                if self.image_aug_max_shift > 0:
                    dy = int(self.rng.integers(-self.image_aug_max_shift, self.image_aug_max_shift + 1))
                    dx = int(self.rng.integers(-self.image_aug_max_shift, self.image_aug_max_shift + 1))
                    if dy != 0 or dx != 0:
                        img = np.roll(img, shift=(dy, dx), axis=(1, 2))
                if self.image_aug_noise_std > 0.0:
                    img = img + self.rng.normal(
                        0.0, self.image_aug_noise_std, size=img.shape
                    ).astype(np.float32)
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
            "label": torch.tensor(rec.label_id, dtype=torch.long),
            "sample_id": rec.sample_id,
            "tool_id": rec.tool_id,
            "timestamp_s": center_t,
            "sensor_t_start": float(win_start),
            "sensor_t_end": float(win_end),
            "image_path": rec.image_path,
        }


def generate_synthetic_multimodal_dataset(
    output_dir: str | Path,
    num_tools: int = 5,
    samples_per_tool: int = 6,
    image_size: int = 64,
    num_sensor_samples: int = 2000,
    include_missing_visual: bool = True,
    seed: int = 42,
) -> Path:
    """Create a tiny synthetic dataset isomorphic to ``hubtru/nonastreda`` layout."""
    root = Path(output_dir)
    rng = np.random.default_rng(seed)
    tool_dir = root / "tool"
    sensors_dir = root / "sensors"
    tool_dir.mkdir(parents=True, exist_ok=True)
    sensors_dir.mkdir(parents=True, exist_ok=True)

    classes = [("sharp", 1, 0.2), ("used", 2, 0.55), ("dulled", 3, 0.9)]
    t_arr = np.arange(num_sensor_samples, dtype=np.float32) / 1000.0

    meta_rows = []
    for t_idx in range(1, num_tools + 1):
        for r_idx in range(1, samples_per_tool + 1):
            sample_id = f"T{t_idx}R{r_idx}B1"
            cls_name, cls_raw_id, amp = classes[(r_idx - 1) % 3]
            fx = amp * 50.0 * np.sin(2.0 * np.pi * 12.0 * t_arr) + rng.normal(0.0, 4.0, num_sensor_samples)
            fy = amp * 35.0 * np.cos(2.0 * np.pi * 8.0 * t_arr) + rng.normal(0.0, 3.0, num_sensor_samples)
            fz = amp * 80.0 + rng.normal(0.0, 6.0, num_sensor_samples)
            forces = np.stack([fx, fy, fz], axis=0).astype(np.float32)
            np.save(sensors_dir / f"{sample_id}.npy", forces)

            rel_img = f"tool/{sample_id}.jpg"
            is_missing = include_missing_visual and t_idx == 1 and r_idx == samples_per_tool
            if not is_missing:
                rgb = np.clip(
                    rng.normal(128.0 * amp, 18.0, size=(image_size, image_size, 3)), 0, 255
                ).astype(np.uint8)
                Image.fromarray(rgb, mode="RGB").save(root / rel_img, format="JPEG")

            meta_rows.append(
                [
                    sample_id,
                    cls_name,
                    cls_raw_id,
                    cls_raw_id,
                    cls_name,
                    "True",
                    "0.0",
                    f"{50.0 * amp:.2f}",
                    "10.0",
                    "",
                    rel_img,
                    "",
                ]
            )

    with (root / "metadata.csv").open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            [
                "sample_id",
                "image_label",
                "image_label_id",
                "force_phase_label",
                "force_phase_name",
                "labels_in_sync",
                "gaps",
                "flank_wear",
                "overhang",
                "chip_file_name",
                "tool_file_name",
                "work_file_name",
            ]
        )
        writer.writerows(meta_rows)

    return root
