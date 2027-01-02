"""Dataset downloader and extractor for the kantine/BotFails industrial subset.

Canonical dataset: ``kantine/BotFails`` on Hugging Face (Apache-2.0, zero-approval).
Default industrial subset (4 tasks, 50 episodes, 57,475 frames @ 30 FPS):
- ``industrial_soldering_anomaly`` (15 episodes)
- ``industrial_screws_sorting_anomaly`` (10 episodes)
- ``industrial_robothon_hatchAndProbe_anomaly`` (15 episodes)
- ``industrial_robothon_buttons_anomaly`` (10 episodes)

Each episode provides:
- Synchronized AV1 RGB video(s): ``observation.images.logitech_1`` / ``logitech_2`` (``480x640x3`` @ 30 FPS)
- 12-channel continuous telemetry in Parquet: 6-DOF ``observation.state`` + 6-DOF ``action`` @ 30 Hz
- Exact per-frame binary labels in CSV: ``0 = normal``, ``1 = anomaly``
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

DEFAULT_HF_REPO_ID = "kantine/BotFails"
DEFAULT_INDUSTRIAL_TASKS: Tuple[str, ...] = (
    "industrial_soldering_anomaly",
    "industrial_screws_sorting_anomaly",
    "industrial_robothon_hatchAndProbe_anomaly",
    "industrial_robothon_buttons_anomaly",
)


def _episode_id(task_name: str, ep_idx: int) -> str:
    short = task_name[:-8] if task_name.endswith("_anomaly") else task_name
    return f"{short}_ep{ep_idx:03d}"


def _read_binary_labels_csv(label_path: Path) -> np.ndarray:
    """Parse BotFails single-column per-frame CSV labels (0/1), skipping any header."""
    labels: List[int] = []
    with label_path.open("r", encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            tok = line.strip().split(",")[0].strip()
            if not tok:
                continue
            try:
                val = int(float(tok))
            except ValueError:
                # Skip optional header row if present
                continue
            labels.append(1 if val > 0 else 0)
    if not labels:
        raise ValueError(f"No valid binary labels parsed from: {label_path}")
    return np.asarray(labels, dtype=np.int64)


def _extract_parquet_sensor(parquet_path: Path) -> Tuple[np.ndarray, np.ndarray]:
    """Read ``(12, N)`` float32 sensor matrix (state + action) and ``(N,)`` timestamps."""
    df = pd.read_parquet(parquet_path)
    state_list = [np.asarray(x, dtype=np.float32).reshape(-1) for x in df["observation.state"].tolist()]
    action_list = [np.asarray(x, dtype=np.float32).reshape(-1) for x in df["action"].tolist()]
    state = np.stack(state_list, axis=0)   # (N, 6)
    action = np.stack(action_list, axis=0) # (N, 6)
    sensor = np.concatenate([state, action], axis=1).T  # (12, N)
    timestamps = np.asarray(df["timestamp"].to_numpy(), dtype=np.float64)
    return (
        np.ascontiguousarray(sensor, dtype=np.float32),
        np.ascontiguousarray(timestamps, dtype=np.float64),
    )


def _decode_video_with_pyav(
    video_path: Path,
    out_dir: Path,
    frame_stride: int,
    max_frames: int,
    jpeg_quality: int = 90,
) -> List[int]:
    import av  # type: ignore[import-not-found]

    extracted: List[int] = []
    out_dir.mkdir(parents=True, exist_ok=True)
    with av.open(str(video_path)) as container:
        for idx, frame in enumerate(container.decode(video=0)):
            if idx >= max_frames:
                break
            if idx % frame_stride != 0:
                continue
            img = frame.to_image()
            img.save(out_dir / f"frame_{idx:06d}.jpg", format="JPEG", quality=jpeg_quality)
            extracted.append(idx)
    return extracted


def _decode_video_with_ffmpeg(
    video_path: Path,
    out_dir: Path,
    frame_stride: int,
    max_frames: int,
) -> List[int]:
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise RuntimeError("ffmpeg binary not found on PATH.")

    tmp_dir = out_dir / "_ffmpeg_tmp"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        ffmpeg_bin,
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(video_path),
        "-vf",
        f"select='not(mod(n\\,{frame_stride}))'",
        "-vsync",
        "0",
        "-q:v",
        "3",
        str(tmp_dir / "seq_%06d.jpg"),
    ]
    subprocess.run(cmd, check=True)

    extracted: List[int] = []
    seq_files = sorted(tmp_dir.glob("seq_*.jpg"))
    for k, seq_file in enumerate(seq_files):
        orig_idx = k * frame_stride
        if orig_idx >= max_frames:
            seq_file.unlink(missing_ok=True)
            continue
        dst = out_dir / f"frame_{orig_idx:06d}.jpg"
        shutil.move(str(seq_file), str(dst))
        extracted.append(orig_idx)

    shutil.rmtree(tmp_dir, ignore_errors=True)
    return extracted


def _decode_video_with_cv2(
    video_path: Path,
    out_dir: Path,
    frame_stride: int,
    max_frames: int,
    jpeg_quality: int = 90,
) -> List[int]:
    import cv2  # type: ignore[import-not-found]

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV failed to open video: {video_path}")
    out_dir.mkdir(parents=True, exist_ok=True)
    extracted: List[int] = []
    idx = 0
    try:
        while idx < max_frames:
            ok, bgr = cap.read()
            if not ok:
                break
            if idx % frame_stride == 0:
                cv2.imwrite(
                    str(out_dir / f"frame_{idx:06d}.jpg"),
                    bgr,
                    [int(cv2.IMWRITE_JPEG_QUALITY), int(jpeg_quality)],
                )
                extracted.append(idx)
            idx += 1
    finally:
        cap.release()
    return extracted


def extract_video_frames(
    video_path: Path,
    out_dir: Path,
    frame_stride: int = 6,
    max_frames: int = 100000,
    jpeg_quality: int = 90,
) -> List[int]:
    """Extract strided JPEG frames from an AV1/H.264 MP4 using cascading decoders."""
    errors: List[str] = []
    for name, fn in (
        (
            "PyAV",
            lambda: _decode_video_with_pyav(
                video_path, out_dir, frame_stride, max_frames, jpeg_quality
            ),
        ),
        (
            "ffmpeg",
            lambda: _decode_video_with_ffmpeg(video_path, out_dir, frame_stride, max_frames),
        ),
        (
            "OpenCV",
            lambda: _decode_video_with_cv2(
                video_path, out_dir, frame_stride, max_frames, jpeg_quality
            ),
        ),
    ):
        try:
            frames = fn()
            if frames:
                return frames
            errors.append(f"{name}: decoded 0 frames")
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{name}: {exc}")

    raise RuntimeError(
        f"Failed to decode video '{video_path}' with all available backends ({'; '.join(errors)}). "
        "Please install 'av' (PyAV) or ensure 'ffmpeg' is available."
    )


def _find_episode_video(task_dir: Path, camera_key: str, ep_idx: int) -> Optional[Path]:
    pattern = f"videos/*/observation.images.{camera_key}/episode_{ep_idx:06d}.mp4"
    matches = sorted(task_dir.glob(pattern))
    return matches[0] if matches else None


def _read_task_fps(task_dir: Path, default_fps: float = 30.0) -> float:
    info_path = task_dir / "meta" / "info.json"
    if not info_path.is_file():
        return default_fps
    try:
        info = json.loads(info_path.read_text(encoding="utf-8"))
        return float(info.get("fps", default_fps))
    except (OSError, ValueError, json.JSONDecodeError):
        return default_fps


def extract_botfails_episodes(
    data_root: str | Path,
    tasks: Sequence[str] = DEFAULT_INDUSTRIAL_TASKS,
    camera_key: str = "logitech_1",
    aux_camera_key: str = "logitech_2",
    include_aux_camera: bool = False,
    frame_stride: int = 6,
    jpeg_quality: int = 90,
    force_extract: bool = False,
) -> int:
    """Extract Parquet telemetry, binary labels, and strided RGB frames per episode."""
    root = Path(data_root)
    extracted_root = root / "extracted"
    extracted_root.mkdir(parents=True, exist_ok=True)
    stride = max(1, int(frame_stride))

    total_eps = 0
    for task in tasks:
        task_dir = root / "BotFails" / "test" / task
        labels_dir = root / "BotFails" / "labels" / task
        if not task_dir.is_dir():
            print(f"[extract] Warning: missing task directory {task_dir}, skipping.")
            continue
        if not labels_dir.is_dir():
            print(f"[extract] Warning: missing labels directory {labels_dir}, skipping.")
            continue

        fps = _read_task_fps(task_dir, default_fps=30.0)
        parquet_files = sorted(task_dir.glob("data/*/episode_*.parquet"))
        if not parquet_files:
            print(f"[extract] Warning: no parquet files found in {task_dir}.")
            continue

        print(f"[extract] Task '{task}': {len(parquet_files)} episodes (fps={fps}, stride={stride})")
        for pq_path in parquet_files:
            stem = pq_path.stem  # e.g. episode_000005
            try:
                ep_idx = int(stem.split("_")[-1])
            except ValueError:
                print(f"[extract] Warning: unexpected parquet name '{pq_path.name}', skipping.")
                continue

            ep_id = _episode_id(task, ep_idx)
            ep_out = extracted_root / ep_id
            meta_file = ep_out / "meta.json"
            if meta_file.is_file() and not force_extract:
                total_eps += 1
                continue

            label_path = labels_dir / f"episode_{ep_idx:06d}_labels.csv"
            if not label_path.is_file():
                print(f"[extract] Warning: missing labels for {ep_id} ({label_path}), skipping.")
                continue

            sensor, timestamps = _extract_parquet_sensor(pq_path)
            labels = _read_binary_labels_csv(label_path)
            n = min(int(sensor.shape[1]), int(timestamps.shape[0]), int(labels.shape[0]))
            if n <= 0:
                print(f"[extract] Warning: empty aligned sequence for {ep_id}, skipping.")
                continue
            sensor = sensor[:, :n]
            timestamps = timestamps[:n]
            labels = labels[:n]

            ep_out.mkdir(parents=True, exist_ok=True)
            np.save(ep_out / "sensor.npy", sensor)
            np.save(ep_out / "timestamps.npy", timestamps)
            np.save(ep_out / "labels.npy", labels)

            frame_indices: List[int] = []
            vid_path = _find_episode_video(task_dir, camera_key, ep_idx)
            if vid_path is not None:
                frames_dir = ep_out / "frames"
                if force_extract and frames_dir.exists():
                    shutil.rmtree(frames_dir)
                frame_indices = extract_video_frames(
                    vid_path,
                    frames_dir,
                    frame_stride=stride,
                    max_frames=n,
                    jpeg_quality=jpeg_quality,
                )
            else:
                print(f"[extract] Warning: missing primary video ({camera_key}) for {ep_id}.")

            aux_extracted = 0
            if include_aux_camera:
                aux_vid = _find_episode_video(task_dir, aux_camera_key, ep_idx)
                if aux_vid is not None:
                    aux_dir = ep_out / "aux_frames"
                    if force_extract and aux_dir.exists():
                        shutil.rmtree(aux_dir)
                    aux_indices = extract_video_frames(
                        aux_vid,
                        aux_dir,
                        frame_stride=stride,
                        max_frames=n,
                        jpeg_quality=jpeg_quality,
                    )
                    aux_extracted = len(aux_indices)

            duration_s = float(timestamps[-1] - timestamps[0]) if n > 1 else 0.0
            meta: Dict[str, object] = {
                "episode_id": ep_id,
                "task_name": task,
                "episode_index": ep_idx,
                "fps": fps,
                "frame_stride": stride,
                "num_sensor_samples": n,
                "sensor_channels": int(sensor.shape[0]),
                "duration_s": duration_s,
                "num_frames": len(frame_indices),
                "num_anomaly_frames": int(sum(int(labels[i]) for i in frame_indices))
                if frame_indices
                else int(labels.sum()),
                "camera_key": camera_key,
                "aux_camera_key": aux_camera_key if include_aux_camera else "",
                "num_aux_frames": aux_extracted,
                "frame_indices": frame_indices,
            }
            meta_file.write_text(json.dumps(meta, indent=2), encoding="utf-8")
            total_eps += 1

    print(f"[extract] Prepared {total_eps} episode(s) under {extracted_root}")
    return total_eps


def download_and_prepare_botfails(
    repo_id: str = DEFAULT_HF_REPO_ID,
    data_root: str | Path = "data/raw/botfails_industrial",
    tasks: Sequence[str] = DEFAULT_INDUSTRIAL_TASKS,
    camera_key: str = "logitech_1",
    aux_camera_key: str = "logitech_2",
    include_aux_camera: bool = False,
    frame_stride: int = 6,
    jpeg_quality: int = 90,
    force_download: bool = False,
    force_extract: bool = False,
) -> Path:
    """Download the requested kantine/BotFails industrial tasks and extract episodes."""
    root = Path(data_root)
    root.mkdir(parents=True, exist_ok=True)
    task_list = list(tasks)

    all_present = all(
        (root / "BotFails" / "test" / t / "meta" / "info.json").is_file()
        and (root / "BotFails" / "labels" / t).is_dir()
        for t in task_list
    )

    if force_download or not all_present:
        try:
            from huggingface_hub import snapshot_download
        except ImportError as exc:
            raise ImportError(
                "Downloading kantine/BotFails requires 'huggingface_hub'. "
                "Please install it (e.g. pip install huggingface_hub)."
            ) from exc

        allow_patterns: List[str] = []
        for task in task_list:
            allow_patterns.extend(
                [
                    f"BotFails/labels/{task}/*.csv",
                    f"BotFails/test/{task}/data/*/*.parquet",
                    f"BotFails/test/{task}/meta/*",
                    f"BotFails/test/{task}/videos/*/observation.images.{camera_key}/*.mp4",
                ]
            )
            if include_aux_camera:
                allow_patterns.append(
                    f"BotFails/test/{task}/videos/*/observation.images.{aux_camera_key}/*.mp4"
                )

        print(f"[download] Fetching {repo_id} ({len(task_list)} industrial tasks) -> {root}")
        snapshot_download(
            repo_id=repo_id,
            repo_type="dataset",
            local_dir=str(root),
            allow_patterns=allow_patterns,
        )
    else:
        print(f"[download] Reusing existing BotFails files in: {root}")

    extract_botfails_episodes(
        data_root=root,
        tasks=task_list,
        camera_key=camera_key,
        aux_camera_key=aux_camera_key,
        include_aux_camera=include_aux_camera,
        frame_stride=frame_stride,
        jpeg_quality=jpeg_quality,
        force_extract=force_extract,
    )
    return root
