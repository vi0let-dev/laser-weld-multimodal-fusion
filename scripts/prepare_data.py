"""Download, extract telemetry/frames, and build the temporal cross-modal index (BotFails)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List

import yaml

# Allow running script directly from repository root: python3 scripts/prepare_data.py
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from data.dataset import generate_synthetic_multimodal_dataset  # noqa: E402
from data.download import (  # noqa: E402
    DEFAULT_HF_REPO_ID,
    DEFAULT_INDUSTRIAL_TASKS,
    download_and_prepare_botfails,
    extract_botfails_episodes,
)
from data.temporal_index import TemporalCrossModalIndex  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare kantine/BotFails industrial binary multimodal dataset and index."
    )
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--repo_id", type=str, default=None)
    parser.add_argument("--data_root", type=str, default=None)
    parser.add_argument(
        "--tasks",
        type=str,
        default=None,
        help="Optional comma-separated BotFails industrial task names.",
    )
    parser.add_argument("--camera_key", type=str, default=None)
    parser.add_argument("--include_aux_camera", action="store_true")
    parser.add_argument("--frame_stride", type=int, default=None)
    parser.add_argument("--index_out", type=str, default=None)
    parser.add_argument("--force_download", action="store_true")
    parser.add_argument("--force_extract", action="store_true")
    parser.add_argument(
        "--skip_download",
        action="store_true",
        help="Do not download from Hugging Face; only extract local videos/parquet and build index.",
    )
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Generate a tiny isomorphic synthetic dataset instead of downloading.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with open(args.config, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    dcfg = cfg["data"]

    repo_id = args.repo_id or dcfg.get("hf_repo_id", DEFAULT_HF_REPO_ID)
    data_root = Path(args.data_root or dcfg["data_root"])
    if args.tasks:
        tasks: List[str] = [t.strip() for t in args.tasks.split(",") if t.strip()]
    else:
        tasks = list(dcfg.get("tasks", DEFAULT_INDUSTRIAL_TASKS))
    camera_key = args.camera_key or str(dcfg.get("camera_key", "logitech_1"))
    aux_camera_key = str(dcfg.get("aux_camera_key", "logitech_2"))
    include_aux = args.include_aux_camera or bool(dcfg.get("include_aux_camera", False))
    frame_stride = int(args.frame_stride if args.frame_stride is not None else dcfg.get("frame_stride", 6))
    index_out = Path(args.index_out or dcfg["index_cache_path"])

    if args.synthetic:
        print(f"[prepare] Generating synthetic BotFails-format dataset at {data_root}")
        generate_synthetic_multimodal_dataset(
            data_root,
            num_episodes=12,
            frames_per_episode=180,
            frame_stride=frame_stride,
            image_size=64,
            sensor_channels=int(cfg.get("model", {}).get("sensor_channels", 12)),
            sensor_fs=float(dcfg.get("sensor_fs", 30.0)),
            include_missing_visual=True,
            seed=int(cfg.get("seed", 42)),
        )
    elif args.skip_download:
        raw_root = data_root / "BotFails" / "test"
        if raw_root.is_dir():
            extract_botfails_episodes(
                data_root=data_root,
                tasks=tasks,
                camera_key=camera_key,
                aux_camera_key=aux_camera_key,
                include_aux_camera=include_aux,
                frame_stride=frame_stride,
                force_extract=args.force_extract,
            )
    else:
        data_root = download_and_prepare_botfails(
            repo_id=repo_id,
            data_root=data_root,
            tasks=tasks,
            camera_key=camera_key,
            aux_camera_key=aux_camera_key,
            include_aux_camera=include_aux,
            frame_stride=frame_stride,
            force_download=args.force_download,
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
    print(f"[prepare] Index saved to: {index_out}")
    print(f"[prepare] Summary: {index.summary()}")


if __name__ == "__main__":
    main()
