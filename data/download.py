"""Dataset downloader and sensor extractor for the Nonastreda multimodal dataset.

Canonical dataset: ``hubtru/nonastreda`` on Hugging Face (CC BY 4.0,
Data in Brief 2025, Mendeley DOI ``10.17632/m892d2wtzh.1``).
- High-resolution RGB imagery: ``tool/*.jpg`` (3100x1000) and ``chip/*.jpg`` (1024x1024),
  plus optional grayscale workpiece image ``work/*.png`` (512x512).
- Raw 1000 Hz 3-axis cutting force signals: ``raw/forces_xyz_raw.mat`` containing
  a MATLAB v5 ``(512, 5)`` cell array ``baseDatastore`` (col 0 = filename, col 3 = ``(3, N)``).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, List, Optional

import numpy as np

DEFAULT_HF_REPO_ID = "hubtru/nonastreda"
DEFAULT_MAT_REL = "raw/forces_xyz_raw.mat"


def _unwrap_mat_str(val: Any) -> str:
    """Extract a clean stem string from a scipy.io.loadmat cell entry."""
    cur = val
    while isinstance(cur, np.ndarray):
        if cur.size == 0:
            return ""
        if cur.dtype.kind in ("U", "S"):
            return str(cur.reshape(-1)[0]).strip()
        cur = cur.reshape(-1)[0]
    return str(cur).strip()


def _unwrap_force_array(val: Any) -> Optional[np.ndarray]:
    """Extract a ``(3, N)`` float32 cutting-force array from a MAT cell entry."""
    cur = val
    while isinstance(cur, np.ndarray) and cur.dtype == object:
        if cur.size == 0:
            return None
        cur = cur.reshape(-1)[0]
    arr = np.asarray(cur, dtype=np.float32)
    if arr.ndim != 2 or arr.size == 0:
        return None
    if arr.shape[0] == 3:
        return np.ascontiguousarray(arr, dtype=np.float32)
    if arr.shape[1] == 3:
        return np.ascontiguousarray(arr.T, dtype=np.float32)
    return None


def extract_forces_mat_to_npy(
    mat_path: str | Path,
    sensors_dir: str | Path,
    force_extract: bool = False,
) -> int:
    """Convert ``raw/forces_xyz_raw.mat`` into per-sample ``sensors/{sample_id}.npy`` files.

    Avoids repeatedly parsing the ~270 MB MATLAB archive during training/inference.
    Returns the number of extracted/present sample arrays.
    """
    mat_file = Path(mat_path)
    out_dir = Path(sensors_dir)
    if not mat_file.is_file():
        raise FileNotFoundError(f"Missing raw force signal file: {mat_file}")

    existing = list(out_dir.glob("*.npy")) if out_dir.is_dir() else []
    if existing and not force_extract:
        print(f"[extract] Reusing {len(existing)} extracted force arrays in: {out_dir}")
        return len(existing)

    try:
        from scipy.io import loadmat
    except ImportError as exc:
        raise ImportError(
            "Extracting raw/forces_xyz_raw.mat requires 'scipy'. "
            "Please install it (e.g. pip install scipy)."
        ) from exc

    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"[extract] Reading {mat_file} (this runs once) ...")
    mat = loadmat(str(mat_file), squeeze_me=False, struct_as_record=False)
    if "baseDatastore" not in mat:
        available = [k for k in mat.keys() if not k.startswith("__")]
        raise KeyError(
            f"Expected 'baseDatastore' cell array in {mat_file}, found keys: {available}"
        )

    store = mat["baseDatastore"]
    if not isinstance(store, np.ndarray) or store.ndim != 2 or store.shape[1] < 4:
        raise ValueError(f"Unexpected baseDatastore shape in {mat_file}: {getattr(store, 'shape', None)}")

    count = 0
    for row_idx in range(store.shape[0]):
        fname = _unwrap_mat_str(store[row_idx, 0])
        if not fname:
            continue
        sample_id = Path(fname).stem
        arr = _unwrap_force_array(store[row_idx, 3])
        if arr is None:
            print(f"[extract] Warning: skipping sample '{sample_id}' (invalid force array).")
            continue
        np.save(out_dir / f"{sample_id}.npy", arr)
        count += 1

    print(f"[extract] Saved {count} force signal files -> {out_dir}")
    return count


def download_and_prepare_nonastreda(
    repo_id: str = DEFAULT_HF_REPO_ID,
    data_root: str | Path = "data/raw/nonastreda",
    visual_modality: str = "tool",
    include_aux_work: bool = False,
    force_download: bool = False,
    force_extract_sensors: bool = False,
) -> Path:
    """Download the required Nonastreda subsets from Hugging Face and extract force arrays.

    Only fetches ``metadata.csv``, ``raw/forces_xyz_raw.mat``, the selected high-res
    RGB modality folder (``tool/*`` or ``chip/*``), and optionally ``work/*`` so cloud
    storage and download time stay minimal.
    """
    root = Path(data_root)
    root.mkdir(parents=True, exist_ok=True)
    modality = str(visual_modality).strip().lower()
    if modality not in ("tool", "chip"):
        raise ValueError(f"Unsupported visual_modality='{visual_modality}'. Expected 'tool' or 'chip'.")

    meta_path = root / "metadata.csv"
    mat_path = root / DEFAULT_MAT_REL
    mod_dir = root / modality
    need_download = force_download or not (meta_path.is_file() and mat_path.is_file() and mod_dir.is_dir())

    if need_download:
        try:
            from huggingface_hub import snapshot_download
        except ImportError as exc:
            raise ImportError(
                "Downloading hubtru/nonastreda requires 'huggingface_hub'. "
                "Please install it (e.g. pip install huggingface_hub)."
            ) from exc

        allow_patterns: List[str] = [
            "metadata.csv",
            DEFAULT_MAT_REL,
            f"{modality}/*",
        ]
        if include_aux_work:
            allow_patterns.append("work/*")

        print(f"[download] Fetching {repo_id} patterns={allow_patterns} -> {root}")
        snapshot_download(
            repo_id=repo_id,
            repo_type="dataset",
            local_dir=str(root),
            allow_patterns=allow_patterns,
        )
    else:
        print(f"[download] Reusing existing Nonastreda files in: {root}")

    extract_forces_mat_to_npy(
        mat_path=mat_path,
        sensors_dir=root / "sensors",
        force_extract=force_extract_sensors,
    )
    return root
