"""Download, verify, and pre-build the temporal cross-modal alignment index."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import yaml

# Allow running script directly from repository root: python3 scripts/prepare_data.py
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from data.dataset import generate_synthetic_weld_dataset  # noqa: E402
from data.download import download_and_extract_dataset  # noqa: E402
from data.temporal_index import TemporalCrossModalIndex  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare Laser Butt Welding dataset and index.")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--zip_path", type=str, default=None)
    parser.add_argument("--extract_dir", type=str, default=None)
    parser.add_argument("--data_root", type=str, default=None)
    parser.add_argument("--index_out", type=str, default=None)
    parser.add_argument("--force_download", action="store_true")
    parser.add_argument("--force_extract", action="store_true")
    parser.add_argument(
        "--skip_download",
        action="store_true",
        help="Only build index from an already-extracted data_root.",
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

    zip_path = args.zip_path or dcfg["zip_path"]
    extract_dir = args.extract_dir or dcfg["extract_dir"]
    data_root = Path(args.data_root or dcfg["data_root"])
    index_out = Path(args.index_out or dcfg["index_cache_path"])

    if args.synthetic:
        print(f"[prepare] Generating synthetic dataset at {data_root}")
        generate_synthetic_weld_dataset(
            data_root,
            num_welds_per_config=4,
            include_missing_lwir=True,
            seed=int(cfg.get("seed", 42)),
        )
    elif not args.skip_download:
        data_root = download_and_extract_dataset(
            url=dcfg["download_url"],
            zip_path=zip_path,
            extract_dir=extract_dir,
            expected_bytes=dcfg.get("expected_bytes"),
            force_download=args.force_download,
            force_extract=args.force_extract,
        )

    index = TemporalCrossModalIndex.from_dataset_root(
        dataset_root=data_root,
        window_samples=int(dcfg["window_samples"]),
        sensor_fs=float(dcfg["sensor_fs"]),
        lag_offset_s=float(dcfg["lag_offset_s"]),
        include_beginning=bool(dcfg.get("include_beginning", False)),
    )
    index.save_json(index_out)
    summary = index.summary()
    print(f"[prepare] Index saved to: {index_out}")
    print(f"[prepare] Summary: {summary}")


if __name__ == "__main__":
    main()
