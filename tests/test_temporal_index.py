"""Unit tests for temporal cross-modal alignment index, radiometric invariance, and weld split."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from data.dataset import (
    LaserWeldMultimodalDataset,
    SensorStandardizer,
    generate_synthetic_weld_dataset,
    split_welds_stratified,
)
from data.temporal_index import TemporalCrossModalIndex, load_thermal_frame


@pytest.fixture(scope="module")
def synthetic_root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    base = tmp_path_factory.mktemp("weld_synth") / "Dataset"
    return generate_synthetic_weld_dataset(
        base, num_welds_per_config=4, include_missing_lwir=True, seed=123
    )


def test_index_build_and_missing_lwir(synthetic_root: Path) -> None:
    idx = TemporalCrossModalIndex.from_dataset_root(
        synthetic_root, window_samples=512, sensor_fs=1000.0, lag_offset_s=0.0
    )
    summary = idx.summary()
    assert summary["num_welds"] == 9
    assert summary["num_labeled_welds"] == 8
    assert "001-015" in summary["missing_lwir_welds"]
    assert idx.welds["001-015"].has_lwir is False
    assert idx.welds["001-000"].frame_idx_min == 1  # 1-based config 001
    assert idx.welds["002-000"].frame_idx_min == 0  # 0-based config 002
    assert summary["label_counts"]["sound"] > 0
    assert summary["label_counts"]["unsound"] > 0
    assert "beginning" not in summary["label_counts"]


def test_query_by_time_range_alignment(synthetic_root: Path) -> None:
    idx = TemporalCrossModalIndex.from_dataset_root(
        synthetic_root, window_samples=512, sensor_fs=1000.0
    )
    res = idx.query_by_time_range(
        "001-000", t_start=0.5, t_end=1.6, include_sensor_records=True, load_images=True
    )
    assert len(res.frames) > 0
    assert len(res.aligned_samples) == len(res.frames)
    assert res.sensor_timestamps is not None and res.sensor_records is not None
    assert res.sensor_records.shape[0] == 3
    assert res.sensor_timestamps[0] >= 0.5 - 1e-6
    assert res.sensor_timestamps[-1] <= 1.6 + 1e-6

    prev_t = -1.0
    for sample in res.aligned_samples:
        assert sample.frame is not None
        assert 0.5 <= sample.frame.timestamp_s <= 1.6
        assert sample.frame.timestamp_s >= prev_t
        prev_t = sample.frame.timestamp_s
        assert sample.sensor_window.shape == (3, 512)
        assert sample.image is not None and sample.image.shape == (1, 32, 32)
        assert np.allclose(sample.modality_mask, [1.0, 1.0])


def test_query_at_timestamp_boundary_lag_and_missing(synthetic_root: Path) -> None:
    idx = TemporalCrossModalIndex.from_dataset_root(
        synthetic_root, window_samples=512, sensor_fs=1000.0, lag_offset_s=0.0
    )
    # Boundary clamping at t=0.0 and t=duration
    s0 = idx.query_at_timestamp("001-000", timestamp_s=0.0, max_frame_dt_s=0.5, load_image=False)
    assert s0.sensor_window.shape == (3, 512)
    assert 0.45 <= s0.valid_ratio <= 0.55

    dur = idx.welds["001-000"].duration_s
    s_end = idx.query_at_timestamp("001-000", timestamp_s=dur, max_frame_dt_s=0.5)
    assert s_end.sensor_window.shape == (3, 512)
    assert 0.45 <= s_end.valid_ratio <= 0.55

    # Lag offset shifts the extracted sensor window center
    w_no_lag, s1, e1, _ = idx.get_sensor_window("001-000", center_t_s=1.0, lag_offset_s=0.0)
    w_lag, s2, e2, _ = idx.get_sensor_window("001-000", center_t_s=1.0, lag_offset_s=0.2)
    assert abs((s2 - s1) - 0.2) < 0.005
    assert abs((e2 - e1) - 0.2) < 0.005
    assert not np.allclose(w_no_lag, w_lag)

    # Missing LWIR weld gracefully degrades modality_mask -> [1.0, 0.0]
    s_miss = idx.query_at_timestamp("001-015", timestamp_s=1.0, load_image=True)
    assert s_miss.frame is None
    assert s_miss.image is None
    assert s_miss.sensor_window.shape == (3, 512)
    assert np.allclose(s_miss.modality_mask, [1.0, 0.0])


def test_radiometric_affine_invariance(tmp_path: Path) -> None:
    rng = np.random.default_rng(7)
    base = rng.normal(435.0, 5.0, size=(32, 32)).astype(np.float32)
    transformed = (12.5 * base + 8000.0).astype(np.float32)

    p1 = tmp_path / "float_k.tiff"
    p2 = tmp_path / "affine_scaled.tiff"
    p3 = tmp_path / "uint16_counts.tiff"
    Image.fromarray(base, mode="F").save(p1)
    Image.fromarray(transformed, mode="F").save(p2)
    Image.fromarray(np.round(transformed).astype(np.uint16)).save(p3)

    t1 = load_thermal_frame(p1, normalize=True)
    t2 = load_thermal_frame(p2, normalize=True)
    t3 = load_thermal_frame(p3, normalize=True)

    assert t1.shape == (1, 32, 32)
    assert np.allclose(t1, t2, atol=5e-5)
    assert np.allclose(t2, t3, atol=1e-2)
    assert abs(float(t1.mean())) < 1e-5
    assert abs(float(t1.std()) - 1.0) < 1e-4


def test_stratified_weld_split_zero_leakage(synthetic_root: Path) -> None:
    idx = TemporalCrossModalIndex.from_dataset_root(synthetic_root)
    splits = split_welds_stratified(idx, split_ratios=(0.5, 0.25, 0.25), seed=42)
    tr, va, te = set(splits["train"]), set(splits["val"]), set(splits["test"])
    assert len(tr) > 0 and len(va) > 0 and len(te) > 0
    assert tr.isdisjoint(va) and tr.isdisjoint(te) and va.isdisjoint(te)
    assert len(tr | va | te) == 8

    # Verify both speed configs appear in every split
    for sp in (tr, va, te):
        cfgs = {w.split("-")[0] for w in sp}
        assert cfgs == {"001", "002"}


def test_json_roundtrip_and_dataset_item(synthetic_root: Path, tmp_path: Path) -> None:
    idx = TemporalCrossModalIndex.from_dataset_root(synthetic_root)
    cache = tmp_path / "temporal_index.json"
    idx.save_json(cache)

    raw_text = cache.read_text(encoding="utf-8")
    assert str(synthetic_root) not in raw_text  # strictly relative paths inside JSON

    loaded = TemporalCrossModalIndex.load_json(cache, dataset_root=synthetic_root)
    assert loaded.summary() == idx.summary()

    splits = split_welds_stratified(loaded, seed=42)
    scaler = SensorStandardizer.fit(loaded, splits["train"])
    ds = LaserWeldMultimodalDataset(loaded, splits["train"], standardizer=scaler, is_train=True)
    assert len(ds) > 0
    item = ds[0]
    assert item["sensor"].shape == (3, 512)
    assert item["image"].shape == (1, 32, 32)
    assert item["modality_mask"].shape == (2,)
    assert item["label"].item() in (0, 1)
