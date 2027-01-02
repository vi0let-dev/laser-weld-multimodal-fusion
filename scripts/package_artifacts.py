"""Package useful training checkpoints, logs, metrics, configs, and plots into a zip archive."""

from __future__ import annotations

import argparse
import fnmatch
import zipfile
from pathlib import Path
from typing import List

ALWAYS_INCLUDE_PATTERNS = (
    "best.pt",
    "*.onnx",
    "metrics_history.json",
    "metrics_history.csv",
    "summary.json",
    "resolved_config.yaml",
    "splits.json",
    "infer_*.json",
    "*.log",
    "*.txt",
    "*.png",
    "*.csv",
    "*.md",
)


def _should_include(path: Path, include_last: bool) -> bool:
    name = path.name
    if include_last and name == "last.pt":
        return True
    return any(fnmatch.fnmatch(name, pat) for pat in ALWAYS_INCLUDE_PATTERNS)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Bundle useful run artifacts into a downloadable zip.")
    parser.add_argument("--runs_dir", type=str, required=True, help="Directory containing run outputs.")
    parser.add_argument("--out_zip", type=str, required=True, help="Destination zip file path.")
    parser.add_argument(
        "--include_last",
        action="store_true",
        help="Also include last.pt checkpoints in the archive (larger file size).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    runs_dir = Path(args.runs_dir).resolve()
    out_zip = Path(args.out_zip).resolve()
    if not runs_dir.is_dir():
        raise FileNotFoundError(f"Runs directory does not exist: {runs_dir}")

    selected: List[Path] = []
    for p in sorted(runs_dir.rglob("*")):
        if not p.is_file():
            continue
        if p.resolve() == out_zip:
            continue
        if _should_include(p, include_last=args.include_last):
            selected.append(p)

    out_zip.parent.mkdir(parents=True, exist_ok=True)
    total_raw_bytes = 0
    manifest_lines = [
        f"Archive: {out_zip.name}",
        f"Source runs_dir: {runs_dir}",
        f"Include last.pt: {args.include_last}",
        f"File count: {len(selected)}",
        "",
        "Files:",
    ]

    with zipfile.ZipFile(out_zip, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in selected:
            rel = p.relative_to(runs_dir).as_posix()
            size = p.stat().st_size
            total_raw_bytes += size
            arcname = f"runs/{rel}"
            zf.write(p, arcname=arcname)
            manifest_lines.append(f"  {arcname}  ({size / (1024 * 1024):.3f} MB)")
        zf.writestr("MANIFEST.txt", "\n".join(manifest_lines) + "\n")

    zip_bytes = out_zip.stat().st_size
    print(f"[package] Archive created: {out_zip}")
    print(
        f"[package] Files: {len(selected)} | "
        f"Raw size: {total_raw_bytes / (1024 * 1024):.2f} MB | "
        f"Zip size: {zip_bytes / (1024 * 1024):.2f} MB"
    )


if __name__ == "__main__":
    main()
