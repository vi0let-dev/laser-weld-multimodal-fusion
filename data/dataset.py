"""PyTorch Dataset, anti-leakage stratified weld splitter, scaler, and synthetic fixture generator."""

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

from data.temporal_index import FrameRecord, TemporalCrossModalIndex, load_thermal_frame


@dataclass
class SensorStandardizer:
    """Channel-wise sensor scaler fitted strictly on training welds (preserves mm scale)."""

    mean: np.ndarray  # shape (3, 1), float32
    std: np.ndarray  # shape (3, 1), float32

    @classmethod
    def fit(
        cls,
        index: TemporalCrossModalIndex,
        train_weld_ids: Sequence[str],
        eps: float = 1e-6,
    ) -> "SensorStandardizer":
        chunks: List[np.ndarray] = []
        for wid in train_weld_ids:
            if wid not in index.welds:
                continue
            _, probes = index._get_sensor_series(wid)
            chunks.append(probes.astype(np.float64))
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


def split_welds_stratified(
    index: TemporalCrossModalIndex,
    split_ratios: Sequence[float] = (0.70, 0.15, 0.15),
    seed: int = 42,
) -> Dict[str, List[str]]:
    """Split labeled welds strictly by ``weld_id``, stratified by speed config (``001``/``002``).

    Guarantees zero weld overlap across train/val/test to prevent sliding-window leakage.
    """
    r_train, r_val, r_test = split_ratios
    total = r_train + r_val + r_test
    if abs(total - 1.0) > 1e-4:
        raise ValueError(f"split_ratios must sum to 1.0, got {split_ratios}")

    groups: Dict[str, List[str]] = {}
    for wid, w in index.welds.items():
        if not w.frames:
            continue
        groups.setdefault(w.config_id, []).append(wid)

    rng = random.Random(seed)
    splits: Dict[str, List[str]] = {"train": [], "val": [], "test": []}

    for cfg_id in sorted(groups.keys()):
        wids = list(groups[cfg_id])
        rng.shuffle(wids)
        n = len(wids)
        if n == 1:
            splits["train"].extend(wids)
        elif n == 2:
            splits["train"].append(wids[0])
            splits["val"].append(wids[1])
        else:
            n_val = max(1, int(round(n * r_val)))
            n_test = max(1, int(round(n * r_test)))
            if n_val + n_test >= n:
                n_val = 1
                n_test = 1
            n_train = n - n_val - n_test
            splits["train"].extend(sorted(wids[:n_train]))
            splits["val"].extend(sorted(wids[n_train : n_train + n_val]))
            splits["test"].extend(sorted(wids[n_train + n_val :]))

    return {k: sorted(v) for k, v in splits.items()}


class LaserWeldMultimodalDataset(Dataset):
    """PyTorch Dataset returning temporally aligned sensor windows and LWIR frames."""

    def __init__(
        self,
        index: TemporalCrossModalIndex,
        weld_ids: Sequence[str],
        standardizer: Optional[SensorStandardizer] = None,
        is_train: bool = False,
        sensor_aug_noise_std: float = 0.0,
        sensor_aug_scale_range: Tuple[float, float] = (1.0, 1.0),
        image_aug_noise_std: float = 0.0,
        image_aug_max_shift: int = 0,
        drop_image_prob: float = 0.0,
        sensor_noise_std: float = 0.0,
        cache_images: bool = False,
        image_size: Optional[int] = None,
        image_channels: int = 1,
        resize_mode: str = "resize",
        image_norm_mode: str = "thermal_zscore",
        seed: int = 42,
    ) -> None:
        self.index = index
        self.weld_ids = list(weld_ids)
        self.frames: List[FrameRecord] = index.all_labeled_frames(self.weld_ids)
        self.standardizer = standardizer
        self.is_train = is_train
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
        return len(self.frames)

    def __getitem__(self, idx: int) -> Dict[str, object]:
        fr = self.frames[idx]
        win, win_start, win_end, _ = self.index.get_sensor_window(
            fr.weld_id, center_t_s=fr.timestamp_s
        )
        if self.standardizer is not None:
            win = self.standardizer.transform(win)
        else:
            win = win.copy()

        if self.cache_images:
            cached = self._image_cache.get(fr.image_path)
            if cached is None:
                cached = load_thermal_frame(
                    self.index.resolve_path(fr.image_path),
                    normalize=True,
                    target_size=self.image_size,
                    resize_mode=self.resize_mode,
                    expected_channels=self.image_channels,
                    norm_mode=self.image_norm_mode,
                )
                self._image_cache[fr.image_path] = cached
            img = cached.copy()
        else:
            img = load_thermal_frame(
                self.index.resolve_path(fr.image_path),
                normalize=True,
                target_size=self.image_size,
                resize_mode=self.resize_mode,
                expected_channels=self.image_channels,
                norm_mode=self.image_norm_mode,
            )
        mask = np.array([1.0, 1.0], dtype=np.float32)

        if self.is_train:
            # Mild physically faithful sensor augmentations
            lo, hi = self.sensor_aug_scale_range
            if hi > lo:
                scale = float(self.rng.uniform(lo, hi))
                win = win * scale
            if self.sensor_aug_noise_std > 0.0:
                win = win + self.rng.normal(0.0, self.sensor_aug_noise_std, size=win.shape).astype(
                    np.float32
                )
            # Mild thermal spatial shift & Gaussian noise (NO color jitter!)
            if self.image_aug_max_shift > 0:
                dy = int(self.rng.integers(-self.image_aug_max_shift, self.image_aug_max_shift + 1))
                dx = int(self.rng.integers(-self.image_aug_max_shift, self.image_aug_max_shift + 1))
                if dy != 0 or dx != 0:
                    img = np.roll(img, shift=(dy, dx), axis=(1, 2))
            if self.image_aug_noise_std > 0.0:
                img = img + self.rng.normal(0.0, self.image_aug_noise_std, size=img.shape).astype(
                    np.float32
                )
        else:
            # Deterministic/controlled eval-time stress tests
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
            "label": torch.tensor(fr.label_id, dtype=torch.long),
            "weld_id": fr.weld_id,
            "frame_idx": fr.frame_idx,
            "timestamp_s": float(fr.timestamp_s),
            "sensor_t_start": float(win_start),
            "sensor_t_end": float(win_end),
            "image_path": fr.image_path,
        }


def _make_thermal_pattern(
    rng: np.random.Generator,
    is_unsound: bool,
    is_beginning: bool,
    size: int = 32,
) -> np.ndarray:
    """Create a 32x32 synthetic thermal radiation field (normalized [0, 1])."""
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    cy = size / 2.0 + rng.uniform(-1.5, 1.5)
    cx = size / 2.0 + rng.uniform(-1.5, 1.5)
    if is_beginning:
        field = rng.normal(0.05, 0.015, size=(size, size))
    elif is_unsound:
        # Discontinuity: cooled central gap splitting the elongated hot pool
        left = np.exp(-(((xx - (cx - 5.0)) ** 2) / 14.0 + ((yy - cy) ** 2) / 20.0))
        right = np.exp(-(((xx - (cx + 5.0)) ** 2) / 14.0 + ((yy - cy) ** 2) / 20.0))
        field = 0.75 * (left + right) + rng.normal(0.08, 0.025, size=(size, size))
    else:
        # Sound fusion: smooth coherent Gaussian keyhole & weld pool
        field = np.exp(-(((xx - cx) ** 2) / 26.0 + ((yy - cy) ** 2) / 18.0)) + rng.normal(
            0.08, 0.02, size=(size, size)
        )
    return np.clip(field, 0.0, 1.5).astype(np.float32)


def generate_synthetic_weld_dataset(
    output_dir: str | Path,
    num_welds_per_config: int = 4,
    include_missing_lwir: bool = True,
    seed: int = 42,
) -> Path:
    """Write a tiny synthetic dataset isomorphic to the real Figshare ``Dataset.zip`` layout.

    Includes:
    - Exact ``Raw/Inductive_Probes/{001,002}/{weld_id}.csv`` headers at 1000 Hz.
    - Mixed 1-based (config ``001``) and 0-based (config ``002``) LWIR frame numbering.
    - Mixed ``I;16`` (uint16 raw counts) and ``F`` (float32 Kelvin) 32x32 TIFF encodings.
    - ``Preprocessed/LWIR/Labels/*.csv`` and ``Labeled_Frames/{sound,unsound}/``.
    - Optional real-style missing-LWIR weld folder ``001-015-missing-data``.
    """
    root = Path(output_dir)
    rng = np.random.default_rng(seed)

    configs = [
        ("001", 2.4, 48, 1),  # duration_s, num_frames, start_frame_idx (1-based)
        ("002", 1.8, 36, 0),  # duration_s, num_frames, start_frame_idx (0-based)
    ]

    for cfg_id, duration_s, num_frames, start_idx in configs:
        probe_dir = root / "Raw" / "Inductive_Probes" / cfg_id
        probe_dir.mkdir(parents=True, exist_ok=True)
        n_samples = int(round(duration_s * 1000.0))
        t_arr = np.arange(n_samples, dtype=np.float64) * 0.001

        for i in range(num_welds_per_config):
            weld_id = f"{cfg_id}-{i:03d}"
            # Alternate TIFF session encoding so both I;16 and F are always exercised
            use_float_tiff = (i % 2) == 1

            # Create physically correlated gap curve: unsound in [0.55, 0.85] of duration
            unsound_start = rng.uniform(0.50, 0.60) * duration_s
            unsound_end = rng.uniform(0.80, 0.88) * duration_s
            begin_end = 0.12 * duration_s

            envelope = np.sin(np.pi * t_arr / duration_s)
            p1 = 0.02 * envelope + rng.normal(0.0, 0.003, size=n_samples)
            p2 = 0.10 * envelope + rng.normal(0.0, 0.004, size=n_samples)
            p3 = 0.16 * envelope + rng.normal(0.0, 0.005, size=n_samples)
            gap_mask = (t_arr >= unsound_start) & (t_arr <= unsound_end)
            p2[gap_mask] += 0.25 + 0.03 * np.sin(2.0 * np.pi * 15.0 * t_arr[gap_mask])
            p3[gap_mask] += 0.42 + 0.05 * np.sin(2.0 * np.pi * 22.0 * t_arr[gap_mask])

            csv_path = probe_dir / f"{weld_id}.csv"
            with csv_path.open("w", encoding="utf-8", newline="") as fh:
                writer = csv.writer(fh)
                writer.writerow(
                    ["Time (s)", "Trigger (V)", "Taster 1 (mm)", "Taster 2 (mm)", "Taster 3 (mm)"]
                )
                for j in range(n_samples):
                    writer.writerow(
                        [
                            f"{t_arr[j]:.3f}",
                            f"{24.0 + rng.normal(0.0, 0.03):.6f}",
                            f"{p1[j]:.8f}",
                            f"{p2[j]:.8f}",
                            f"{p3[j]:.8f}",
                        ]
                    )

            raw_lwir_dir = root / "Raw" / "LWIR" / weld_id
            raw_lwir_dir.mkdir(parents=True, exist_ok=True)
            lbl_root = root / "Preprocessed" / "LWIR" / "Labeled_Frames" / weld_id
            (lbl_root / "sound").mkdir(parents=True, exist_ok=True)
            (lbl_root / "unsound").mkdir(parents=True, exist_ok=True)
            labels_csv_dir = root / "Preprocessed" / "LWIR" / "Labels"
            labels_csv_dir.mkdir(parents=True, exist_ok=True)

            label_rows: List[Tuple[int, int, str]] = []
            denom = max(num_frames - 1, 1)
            for k in range(num_frames):
                fidx = start_idx + k
                ts = (k / denom) * duration_s
                is_beg = ts < begin_end
                is_uns = (not is_beg) and (unsound_start <= ts <= unsound_end)
                pat = _make_thermal_pattern(rng, is_unsound=is_uns, is_beginning=is_beg)

                if use_float_tiff:
                    # Session 2 style: float32 Kelvin (~430..450)
                    arr = (425.0 + 25.0 * pat).astype(np.float32)
                    im = Image.fromarray(arr, mode="F")
                else:
                    # Session 1 style: I;16 raw uint16 counts (~10000..37000)
                    arr = np.clip(10000.0 + 27000.0 * pat, 0, 65535).astype(np.uint16)
                    im = Image.fromarray(arr)

                fname = f"{weld_id}-{fidx:03d}.tiff"
                im.save(raw_lwir_dir / fname, format="TIFF")
                if is_beg:
                    label_rows.append((k, fidx, "Beginning"))
                elif is_uns:
                    im.save(lbl_root / "unsound" / fname, format="TIFF")
                    label_rows.append((k, fidx, "Unsound"))
                else:
                    im.save(lbl_root / "sound" / fname, format="TIFF")
                    label_rows.append((k, fidx, "Sound"))

            with (labels_csv_dir / f"{weld_id}.csv").open("w", encoding="utf-8", newline="") as fh:
                writer = csv.writer(fh)
                writer.writerow(["", "Frame", "Label"])
                for r in label_rows:
                    writer.writerow(list(r))

    if include_missing_lwir:
        # Mirror real missing-LWIR weld 001-015
        wid = "001-015"
        probe_dir = root / "Raw" / "Inductive_Probes" / "001"
        n_samples = 2000
        t_arr = np.arange(n_samples, dtype=np.float64) * 0.001
        with (probe_dir / f"{wid}.csv").open("w", encoding="utf-8", newline="") as fh:
            writer = csv.writer(fh)
            writer.writerow(
                ["Time (s)", "Trigger (V)", "Taster 1 (mm)", "Taster 2 (mm)", "Taster 3 (mm)"]
            )
            for j in range(n_samples):
                env = np.sin(np.pi * t_arr[j] / 2.0)
                writer.writerow(
                    [
                        f"{t_arr[j]:.3f}",
                        "24.000000",
                        f"{0.02 * env:.8f}",
                        f"{0.11 * env:.8f}",
                        f"{0.18 * env:.8f}",
                    ]
                )
        (root / "Raw" / "LWIR" / f"{wid}-missing-data").mkdir(parents=True, exist_ok=True)

    return root
