"""Dataset downloader and extractor for Figshare Laser Beam Butt Welding Dataset."""

from __future__ import annotations

import shutil
import subprocess
import urllib.request
import zipfile
from pathlib import Path
from typing import Optional

DEFAULT_DOWNLOAD_URL = "https://ndownloader.figshare.com/files/50684688"
DEFAULT_EXPECTED_BYTES = 90442191


def _download_with_urllib(url: str, dest: Path, timeout: int = 120) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp, dest.open("wb") as fh:
        shutil.copyfileobj(resp, fh, length=1024 * 1024)


def _download_with_curl(url: str, dest: Path, timeout: int = 300) -> None:
    cmd = [
        "curl",
        "-fL",
        "--retry",
        "3",
        "--retry-delay",
        "2",
        "--max-time",
        str(timeout),
        "-o",
        str(dest),
        url,
    ]
    subprocess.run(cmd, check=True)


def verify_zip_archive(zip_path: Path, expected_bytes: Optional[int] = None) -> None:
    """Verify file existence, optional byte size, and ZIP integrity."""
    if not zip_path.exists():
        raise FileNotFoundError(f"Archive not found: {zip_path}")
    actual_bytes = zip_path.stat().st_size
    if expected_bytes is not None and actual_bytes != expected_bytes:
        raise ValueError(
            f"Archive size mismatch for {zip_path}: got {actual_bytes} bytes, "
            f"expected {expected_bytes} bytes."
        )
    if not zipfile.is_zipfile(zip_path):
        raise ValueError(f"File is not a valid ZIP archive: {zip_path}")


def download_and_extract_dataset(
    url: str = DEFAULT_DOWNLOAD_URL,
    zip_path: str | Path = "data/raw/Dataset.zip",
    extract_dir: str | Path = "data/raw",
    expected_bytes: Optional[int] = DEFAULT_EXPECTED_BYTES,
    force_download: bool = False,
    force_extract: bool = False,
) -> Path:
    """Download Dataset.zip (if absent or invalid) and extract to extract_dir.

    Returns the resolved ``Dataset`` root directory containing ``Raw/`` and
    ``Preprocessed/``.
    """
    zip_file = Path(zip_path)
    target_dir = Path(extract_dir)
    dataset_root = target_dir / "Dataset"

    if dataset_root.exists() and (dataset_root / "Raw").exists() and not force_extract:
        print(f"[download] Dataset already extracted at: {dataset_root}")
        return dataset_root

    zip_file.parent.mkdir(parents=True, exist_ok=True)
    need_download = force_download or not zip_file.exists()
    if not need_download and expected_bytes is not None:
        if zip_file.stat().st_size != expected_bytes or not zipfile.is_zipfile(zip_file):
            print(f"[download] Existing archive invalid/incomplete, re-downloading: {zip_file}")
            need_download = True

    if need_download:
        print(f"[download] Fetching {url} -> {zip_file}")
        tmp_path = zip_file.with_suffix(".zip.part")
        try:
            if shutil.which("curl") is not None:
                _download_with_curl(url, tmp_path)
            else:
                _download_with_urllib(url, tmp_path)
            verify_zip_archive(tmp_path, expected_bytes=expected_bytes)
            tmp_path.replace(zip_file)
        except Exception:
            if tmp_path.exists():
                tmp_path.unlink()
            raise
    else:
        verify_zip_archive(zip_file, expected_bytes=expected_bytes)
        print(f"[download] Reusing verified archive: {zip_file}")

    target_dir.mkdir(parents=True, exist_ok=True)
    print(f"[download] Extracting {zip_file} -> {target_dir}")
    with zipfile.ZipFile(zip_file, "r") as zf:
        zf.extractall(target_dir)

    if not dataset_root.exists():
        raise RuntimeError(
            f"Extraction completed but expected folder '{dataset_root}' was not found."
        )
    print(f"[download] Done. Dataset root: {dataset_root}")
    return dataset_root
