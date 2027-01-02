"""Prepare single-image + 4 sensors x 3 features (12 channels) multimodal data.

Supports three sources:
1. ``botfails_4sensor`` (default): Downloads the 4 industrial tasks from
   ``kantine/BotFails`` (single camera ``logitech_1`` only), selects 4 raw sensor
   channels (default ``0,1,2,3``), and derives 2 causal features per sensor
   (rate of change + trailing rolling std) -> ``(12, N)`` ``float32``.
2. ``custom``: Reads user-supplied episodes from ``<custom_root>/episodes/*/``
   containing ``sensor.csv`` + single-camera images (``frames/*.jpg|*.png`` or an
   ``image_file``/``image_path`` column). Accepts either 4 raw sensor columns
   (derives rate + rolling std) or 12 precomputed ``4 x 3`` columns directly.
3. ``--synthetic``: Generates a tiny isomorphic synthetic dataset strictly for
   smoke testing without downloading external data.

Channel layout (interleaved per sensor):
``[s0_val, s0_rate, s0_rstd, s1_val, s1_rate, s1_rstd,
   s2_val, s2_rate, s2_rstd, s3_val, s3_rate, s3_rstd]``
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import yaml
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from data.download import (  # noqa: E402
    DEFAULT_HF_REPO_ID,
    DEFAULT_INDUSTRIAL_TASKS,
    download_and_prepare_botfails,
    extract_botfails_episodes,
)
from data.temporal_index import TemporalCrossModalIndex  # noqa: E402

SCHEMA_TAG = "4sensors_x_3features"
FEATURE_TYPES: Tuple[str, ...] = ("value", "rate_of_change", "rolling_std")
RESERVED_CSV_COLS = {
    "timestamp",
    "time",
    "time_s",
    "label",
    "frame_index",
    "frame_idx",
    "image_file",
    "image_path",
    "task_name",
    "episode_id",
}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def build_4sensor_12ch(
    raw_4ch: np.ndarray,
    timestamps: np.ndarray,
    fps: float = 30.0,
    rolling_window: int = 15,
) -> np.ndarray:
    """Expand ``(4, N)`` raw sensor readings into ``(12, N)`` ``[val, rate, rstd] x 4``."""
    arr = np.asarray(raw_4ch, dtype=np.float32)
    if arr.ndim != 2 or arr.shape[0] != 4:
        raise ValueError(f"Expected raw_4ch shape (4, N), got {arr.shape}")
    n = int(arr.shape[1])
    if n == 0:
        return np.zeros((12, 0), dtype=np.float32)

    win = max(1, int(rolling_window))
    ts = np.asarray(timestamps, dtype=np.float64).reshape(-1)
    if ts.shape[0] != n:
        raise ValueError(f"timestamps length ({ts.shape[0]}) != sensor length ({n})")

    # 1. Current value
    val = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)

    # 2. Causal 1st-order rate of change: dx / dt (index 0 padded with 0.0)
    rate = np.zeros_like(val, dtype=np.float32)
    if n > 1:
        default_dt = 1.0 / max(float(fps), 1.0)
        dt = np.diff(ts)
        dt = np.where((dt > 1e-6) & np.isfinite(dt), dt, default_dt)
        dx = np.diff(val, axis=1)
        rate[:, 1:] = (dx / dt[np.newaxis, :]).astype(np.float32)

    # 3. Causal trailing rolling standard deviation (ddof=0)
    rstd = (
        pd.DataFrame(val.T)
        .rolling(window=win, min_periods=1)
        .std(ddof=0)
        .fillna(0.0)
        .to_numpy(dtype=np.float32)
        .T
    )

    out = np.empty((12, n), dtype=np.float32)
    for s_idx in range(4):
        base = s_idx * 3
        out[base + 0] = val[s_idx]
        out[base + 1] = rate[s_idx]
        out[base + 2] = rstd[s_idx]

    return np.ascontiguousarray(np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0), dtype=np.float32)


def _parse_sensor_indices(spec: str) -> List[int]:
    indices = [int(tok.strip()) for tok in spec.split(",") if tok.strip()]
    if len(indices) != 4:
        raise ValueError(f"--sensor_indices must specify exactly 4 indices, got {indices}")
    return indices


def _parse_binary_label(val: object) -> int:
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return 0
    s = str(val).strip().lower()
    if s in ("1", "1.0", "true", "yes", "anomaly", "defect", "abnormal", "fault", "fail"):
        return 1
    if s in ("0", "0.0", "false", "no", "normal", "ok", "good", "pass"):
        return 0
    try:
        return 1 if float(s) > 0.0 else 0
    except ValueError:
        return 0


def _save_as_jpeg(src: Path, dst: Path, quality: int = 90) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src.suffix.lower() in (".jpg", ".jpeg"):
        shutil.copy2(src, dst)
        return
    with Image.open(src) as im:
        im.convert("RGB").save(dst, format="JPEG", quality=quality)


def transform_botfails_to_4sensor(
    data_root: str | Path,
    sensor_indices: Sequence[int] = (0, 1, 2, 3),
    rolling_window: int = 15,
    force_extract: bool = False,
) -> int:
    """Convert extracted BotFails episodes into 4-sensor x 3-feature (12-ch) format idempotently."""
    root = Path(data_root)
    extracted_root = root / "extracted"
    if not extracted_root.is_dir():
        raise FileNotFoundError(f"Missing extracted directory: {extracted_root}")

    idx_list = [int(i) for i in sensor_indices]
    if len(idx_list) != 4:
        raise ValueError(f"Expected exactly 4 sensor_indices, got {idx_list}")

    transformed = 0
    skipped = 0
    for meta_path in sorted(extracted_root.glob("*/meta.json")):
        ep_dir = meta_path.parent
        meta = json.loads(meta_path.read_text(encoding="utf-8"))

        if (
            meta.get("sensor_schema") == SCHEMA_TAG
            and meta.get("sensor_indices") == idx_list
            and int(meta.get("rolling_window", -1)) == int(rolling_window)
            and not force_extract
        ):
            skipped += 1
            continue

        sensor_path = ep_dir / "sensor.npy"
        raw_backup_path = ep_dir / "sensor_raw.npy"
        ts_path = ep_dir / "timestamps.npy"
        if not sensor_path.is_file():
            print(f"[4sensor] Warning: missing {sensor_path}, skipping.")
            continue

        if raw_backup_path.is_file():
            raw_all = np.load(raw_backup_path)
        else:
            raw_all = np.load(sensor_path)
            if meta.get("sensor_schema") == SCHEMA_TAG:
                raise RuntimeError(
                    f"Episode {ep_dir.name} is already transformed without sensor_raw.npy backup. "
                    "Pass --force_extract after re-extracting raw parquet files."
                )
            np.save(raw_backup_path, raw_all)

        max_ch = int(raw_all.shape[0])
        for ch in idx_list:
            if ch < 0 or ch >= max_ch:
                raise IndexError(
                    f"sensor index {ch} out of range for {ep_dir.name} with {max_ch} channels."
                )

        raw_4ch = raw_all[idx_list, :]
        fps = float(meta.get("fps", 30.0))
        if ts_path.is_file():
            timestamps = np.load(ts_path).astype(np.float64)
        else:
            timestamps = np.arange(raw_4ch.shape[1], dtype=np.float64) / max(fps, 1e-6)

        feat_12ch = build_4sensor_12ch(
            raw_4ch=raw_4ch,
            timestamps=timestamps,
            fps=fps,
            rolling_window=rolling_window,
        )
        np.save(sensor_path, feat_12ch)

        meta.update(
            {
                "sensor_schema": SCHEMA_TAG,
                "num_sensors": 4,
                "features_per_sensor": 3,
                "sensor_channels": 12,
                "sensor_indices": idx_list,
                "feature_types": list(FEATURE_TYPES),
                "rolling_window": int(rolling_window),
                "aux_camera_key": "",
                "num_aux_frames": 0,
            }
        )
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        transformed += 1

    print(
        f"[4sensor] BotFails transformation complete: transformed={transformed}, "
        f"skipped_idempotent={skipped}"
    )
    return transformed + skipped


def prepare_custom_4sensor_dataset(
    custom_root: str | Path,
    out_root: str | Path,
    default_fps: float = 30.0,
    frame_stride: int = 1,
    rolling_window: int = 15,
    jpeg_quality: int = 90,
    force_extract: bool = False,
) -> int:
    """Ingest user-supplied ``<custom_root>/episodes/*/sensor.csv`` + single-camera images."""
    croot = Path(custom_root)
    episodes_dir = croot / "episodes"
    if not episodes_dir.is_dir():
        raise FileNotFoundError(
            f"Expected custom episodes directory at: {episodes_dir} "
            "(layout: <custom_root>/episodes/<episode_id>/sensor.csv + frames/)"
        )

    extracted_root = Path(out_root) / "extracted"
    extracted_root.mkdir(parents=True, exist_ok=True)
    stride = max(1, int(frame_stride))

    ep_dirs = sorted([d for d in episodes_dir.iterdir() if d.is_dir()])
    if not ep_dirs:
        raise FileNotFoundError(f"No episode subdirectories found in: {episodes_dir}")

    processed = 0
    for ep_idx, src_ep in enumerate(ep_dirs):
        ep_id = src_ep.name
        dst_ep = extracted_root / ep_id
        meta_file = dst_ep / "meta.json"
        if meta_file.is_file() and not force_extract:
            processed += 1
            continue

        csv_path = src_ep / "sensor.csv"
        if not csv_path.is_file():
            print(f"[custom] Warning: missing sensor.csv in {src_ep}, skipping.")
            continue

        df = pd.read_csv(csv_path)
        if df.empty:
            print(f"[custom] Warning: empty sensor.csv in {src_ep}, skipping.")
            continue

        col_lower_map = {c.lower().strip(): c for c in df.columns}
        sensor_cols = [c for c in df.columns if c.lower().strip() not in RESERVED_CSV_COLS]
        if len(sensor_cols) not in (4, 12):
            raise ValueError(
                f"Episode '{ep_id}' sensor.csv has {len(sensor_cols)} sensor columns ({sensor_cols}). "
                "Expected either 4 raw sensor columns (script derives rate_of_change + rolling_std) "
                "or 12 precomputed columns (4 sensors x 3 features)."
            )

        sensor_vals = (
            df[sensor_cols]
            .apply(pd.to_numeric, errors="coerce")
            .fillna(0.0)
            .to_numpy(dtype=np.float32)
            .T
        )
        n = int(sensor_vals.shape[1])

        ts_col = next(
            (col_lower_map[k] for k in ("timestamp", "time_s", "time") if k in col_lower_map),
            None,
        )
        if ts_col is not None:
            timestamps = pd.to_numeric(df[ts_col], errors="coerce").to_numpy(dtype=np.float64)
            if not np.all(np.isfinite(timestamps)):
                timestamps = np.arange(n, dtype=np.float64) / max(float(default_fps), 1e-6)
        else:
            timestamps = np.arange(n, dtype=np.float64) / max(float(default_fps), 1e-6)

        if n > 1:
            dts = np.diff(timestamps)
            pos_dts = dts[(dts > 1e-6) & np.isfinite(dts)]
            fps = float(1.0 / np.median(pos_dts)) if pos_dts.size > 0 else float(default_fps)
        else:
            fps = float(default_fps)

        if len(sensor_cols) == 4:
            feat_12ch = build_4sensor_12ch(
                raw_4ch=sensor_vals,
                timestamps=timestamps,
                fps=fps,
                rolling_window=rolling_window,
            )
            mode_note = "derived_from_4raw"
        else:
            feat_12ch = np.ascontiguousarray(
                np.nan_to_num(sensor_vals, nan=0.0, posinf=0.0, neginf=0.0), dtype=np.float32
            )
            mode_note = "precomputed_12ch"

        lbl_col = col_lower_map.get("label")
        if lbl_col is not None:
            labels = np.asarray([_parse_binary_label(v) for v in df[lbl_col].tolist()], dtype=np.int64)
        else:
            labels = np.zeros(n, dtype=np.int64)

        task_col = col_lower_map.get("task_name")
        task_name = str(df[task_col].iloc[0]).strip() if task_col is not None and len(df) > 0 else "custom_4sensor"

        dst_ep.mkdir(parents=True, exist_ok=True)
        np.save(dst_ep / "sensor.npy", feat_12ch)
        np.save(dst_ep / "timestamps.npy", timestamps)
        np.save(dst_ep / "labels.npy", labels)

        # Single-camera image alignment
        dst_frames = dst_ep / "frames"
        if force_extract and dst_frames.exists():
            shutil.rmtree(dst_frames)
        dst_frames.mkdir(parents=True, exist_ok=True)

        img_col = col_lower_map.get("image_file") or col_lower_map.get("image_path")
        frame_indices: List[int] = []
        if img_col is not None:
            for row_idx in range(0, n, stride):
                raw_ref = df[img_col].iloc[row_idx]
                if raw_ref is None or (isinstance(raw_ref, float) and np.isnan(raw_ref)):
                    continue
                ref_str = str(raw_ref).strip()
                if not ref_str:
                    continue
                src_img = Path(ref_str)
                if not src_img.is_absolute():
                    src_img = src_ep / ref_str
                if src_img.is_file():
                    _save_as_jpeg(src_img, dst_frames / f"frame_{row_idx:06d}.jpg", quality=jpeg_quality)
                    frame_indices.append(row_idx)
        else:
            src_frames_dir = src_ep / "frames"
            if src_frames_dir.is_dir():
                src_imgs = sorted(
                    p for p in src_frames_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS
                )
                for row_idx in range(0, min(n, len(src_imgs)), stride):
                    _save_as_jpeg(
                        src_imgs[row_idx],
                        dst_frames / f"frame_{row_idx:06d}.jpg",
                        quality=jpeg_quality,
                    )
                    frame_indices.append(row_idx)

        duration_s = float(timestamps[-1] - timestamps[0]) if n > 1 else 0.0
        meta: Dict[str, object] = {
            "episode_id": ep_id,
            "task_name": task_name,
            "episode_index": ep_idx,
            "fps": fps,
            "frame_stride": stride,
            "num_sensor_samples": n,
            "sensor_channels": 12,
            "sensor_schema": SCHEMA_TAG,
            "num_sensors": 4,
            "features_per_sensor": 3,
            "sensor_mode": mode_note,
            "sensor_columns": sensor_cols,
            "feature_types": list(FEATURE_TYPES) if mode_note == "derived_from_4raw" else ["precomputed"],
            "rolling_window": int(rolling_window) if mode_note == "derived_from_4raw" else 0,
            "duration_s": duration_s,
            "num_frames": len(frame_indices),
            "num_anomaly_frames": int(sum(int(labels[i]) for i in frame_indices))
            if frame_indices
            else int(labels.sum()),
            "camera_key": "single_camera",
            "aux_camera_key": "",
            "num_aux_frames": 0,
            "frame_indices": frame_indices,
        }
        meta_file.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        processed += 1

    print(f"[custom] Prepared {processed} episode(s) under {extracted_root}")
    return processed


def generate_synthetic_4sensor_dataset(
    output_dir: str | Path,
    num_episodes: int = 12,
    frames_per_episode: int = 180,
    frame_stride: int = 6,
    image_size: int = 64,
    sensor_fs: float = 30.0,
    rolling_window: int = 15,
    include_missing_visual: bool = True,
    seed: int = 42,
) -> Path:
    """Create a synthetic dataset matching single-image + 4-sensor x 3-feature schema."""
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

        labels = np.zeros(frames_per_episode, dtype=np.int64)
        if ep_global > 0:
            s_lo = frames_per_episode // 2
            s_hi = min(frames_per_episode, s_lo + frames_per_episode // 3)
            labels[s_lo:s_hi] = 1

        raw_4ch = np.zeros((4, frames_per_episode), dtype=np.float32)
        for ch in range(4):
            freq = 0.5 + 0.2 * ch
            base = 20.0 * np.sin(2.0 * np.pi * freq * t_arr + 0.4 * ch)
            shift = 15.0 * labels.astype(np.float64) * (1.0 if ch % 2 == 0 else -0.8)
            noise = rng.normal(0.0, 1.5, size=frames_per_episode)
            raw_4ch[ch] = (base + shift + noise).astype(np.float32)

        feat_12ch = build_4sensor_12ch(
            raw_4ch=raw_4ch,
            timestamps=t_arr,
            fps=sensor_fs,
            rolling_window=rolling_window,
        )
        np.save(ep_dir / "sensor_raw.npy", raw_4ch)
        np.save(ep_dir / "sensor.npy", feat_12ch)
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
            "sensor_channels": 12,
            "sensor_schema": SCHEMA_TAG,
            "num_sensors": 4,
            "features_per_sensor": 3,
            "sensor_indices": [0, 1, 2, 3],
            "feature_types": list(FEATURE_TYPES),
            "rolling_window": int(rolling_window),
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare single-image + 4 sensors x 3 features (12-ch) dataset and temporal index."
    )
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument(
        "--source",
        type=str,
        default="botfails_4sensor",
        choices=["botfails_4sensor", "custom"],
        help="Dataset source mode: 'botfails_4sensor' (default) or 'custom'.",
    )
    parser.add_argument("--repo_id", type=str, default=None)
    parser.add_argument("--data_root", type=str, default=None)
    parser.add_argument(
        "--custom_root",
        type=str,
        default=None,
        help="Root directory of custom dataset containing episodes/<episode_id>/sensor.csv + frames/.",
    )
    parser.add_argument("--tasks", type=str, default=None)
    parser.add_argument("--camera_key", type=str, default=None)
    parser.add_argument("--frame_stride", type=int, default=None)
    parser.add_argument(
        "--sensor_indices",
        type=str,
        default="0,1,2,3",
        help="Comma-separated 4 channel indices extracted from BotFails raw telemetry.",
    )
    parser.add_argument(
        "--rolling_window",
        type=int,
        default=15,
        help="Trailing window size (samples) for causal rolling standard deviation.",
    )
    parser.add_argument("--index_out", type=str, default="data/processed/temporal_index_4sensor.json")
    parser.add_argument("--force_download", action="store_true")
    parser.add_argument("--force_extract", action="store_true")
    parser.add_argument("--skip_download", action="store_true")
    parser.add_argument("--synthetic", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with open(args.config, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    dcfg = cfg["data"]

    repo_id = args.repo_id or dcfg.get("hf_repo_id", DEFAULT_HF_REPO_ID)
    data_root = Path(args.data_root or dcfg["data_root"])
    tasks = (
        [t.strip() for t in args.tasks.split(",") if t.strip()]
        if args.tasks
        else list(dcfg.get("tasks", DEFAULT_INDUSTRIAL_TASKS))
    )
    camera_key = args.camera_key or str(dcfg.get("camera_key", "logitech_1"))
    frame_stride = int(
        args.frame_stride if args.frame_stride is not None else dcfg.get("frame_stride", 6)
    )
    sensor_indices = _parse_sensor_indices(args.sensor_indices)
    rolling_window = max(1, int(args.rolling_window))
    index_out = Path(args.index_out)

    if args.synthetic:
        print(f"[prepare_4sensor] Generating synthetic 4-sensor x 3-feature dataset at {data_root}")
        generate_synthetic_4sensor_dataset(
            data_root,
            num_episodes=12,
            frames_per_episode=180,
            frame_stride=frame_stride,
            image_size=64,
            sensor_fs=float(dcfg.get("sensor_fs", 30.0)),
            rolling_window=rolling_window,
            include_missing_visual=True,
            seed=int(cfg.get("seed", 42)),
        )
    elif args.source == "custom":
        if not args.custom_root:
            raise ValueError("--source custom requires --custom_root pointing to your dataset root.")
        prepare_custom_4sensor_dataset(
            custom_root=args.custom_root,
            out_root=data_root,
            default_fps=float(dcfg.get("sensor_fs", 30.0)),
            frame_stride=frame_stride,
            rolling_window=rolling_window,
            force_extract=args.force_extract,
        )
    else:
        if args.skip_download:
            raw_root = data_root / "BotFails" / "test"
            if raw_root.is_dir():
                extract_botfails_episodes(
                    data_root=data_root,
                    tasks=tasks,
                    camera_key=camera_key,
                    include_aux_camera=False,
                    frame_stride=frame_stride,
                    force_extract=args.force_extract,
                )
        else:
            data_root = download_and_prepare_botfails(
                repo_id=repo_id,
                data_root=data_root,
                tasks=tasks,
                camera_key=camera_key,
                include_aux_camera=False,
                frame_stride=frame_stride,
                force_download=args.force_download,
                force_extract=args.force_extract,
            )
        transform_botfails_to_4sensor(
            data_root=data_root,
            sensor_indices=sensor_indices,
            rolling_window=rolling_window,
            force_extract=args.force_extract,
        )

    index = TemporalCrossModalIndex.from_dataset_root(
        dataset_root=data_root,
        window_samples=int(dcfg["window_samples"]),
        sensor_fs=float(dcfg["sensor_fs"]),
        lag_offset_s=float(dcfg["lag_offset_s"]),
        max_cached_episodes=dcfg.get("max_cached_episodes", None),
    )
    index.save_json(index_out)
    print(f"[prepare_4sensor] Index saved to: {index_out}")
    print(f"[prepare_4sensor] Summary: {index.summary()}")


if __name__ == "__main__":
    main()
