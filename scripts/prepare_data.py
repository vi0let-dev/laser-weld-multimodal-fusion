"""Download, extract force signals, and build the temporal cross-modal alignment index (Nonastreda)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

# Allow running script directly from repository root: python3 scripts/prepare_data.py
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from data.dataset import generate_synthetic_multimodal_dataset  # noqa: E402
from data.download import download_and_prepare_nonastreda, extract_forces_mat_to_npy  # noqa: E402
from data.temporal_index import TemporalCrossModalIndex  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare Nonastreda multimodal dataset and index.")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--repo_id", type=str, default=None)
    parser.add_argument("--data_root", type=str, default=None)
    parser.add_argument("--visual_modality", type=str, default=None, choices=["tool", "chip"])
    parser.add_argument("--index_out", type=str, default=None)
    parser.add_argument("--include_aux_work", action="store_true")
    parser.add_argument("--force_download", action="store_true")
    parser.add_argument("--force_extract", action="store_true")
    parser.add_argument(
        "--skip_download",
        action="store_true",
        help="Do not download from Hugging Face; only extract .mat (if needed) and build index.",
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

    repo_id = args.repo_id or dcfg.get("hf_repo_id", "hubtru/nonastreda")
    data_root = Path(args.data_root or dcfg["data_root"])
    visual_modality = args.visual_modality or dcfg.get("visual_modality", "tool")
    include_aux = args.include_aux_work or bool(dcfg.get("include_aux_work", False))
    index_out = Path(args.index_out or dcfg["index_cache_path"])

    if args.synthetic:
        print(f"[prepare] Generating synthetic Nonastreda-format dataset at {data_root}")
        generate_synthetic_multimodal_dataset(
            data_root,
            num_tools=5,
            samples_per_tool=6,
            image_size=64,
            include_missing_visual=True,
            seed=int(cfg.get("seed", 42)),
        )
    elif args.skip_download:
        mat_path = data_root / "raw" / "forces_xyz_raw.mat"
        if mat_path.is_file():
            extract_forces_mat_to_npy(
                mat_path=mat_path,
                sensors_dir=data_root / "sensors",
                force_extract=args.force_extract,
            )
    else:
        data_root = download_and_prepare_nonastreda(
            repo_id=repo_id,
            data_root=data_root,
            visual_modality=visual_modality,
            include_aux_work=include_aux,
            force_download=args.force_download,
            force_extract_sensors=args.force_extract,
        )

    index = TemporalCrossModalIndex.from_dataset_root(
        dataset_root=data_root,
        window_samples=int(dcfg["window_samples"]),
        sensor_fs=float(dcfg["sensor_fs"]),
        lag_offset_s=float(dcfg["lag_offset_s"]),
        visual_modality=visual_modality,
        max_cached_samples=dcfg.get("max_cached_samples", None),
    )
    index.save_json(index_out)
    print(f"[prepare] Index saved to: {index_out}")
    print(f"[prepare] Summary: {index.summary()}")


if __name__ == "__main__":
    main()
