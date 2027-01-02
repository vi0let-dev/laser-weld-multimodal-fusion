"""Unit tests for Nonastreda temporal cross-modal index, RGB normalization, and tool-grouped split."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from data.dataset import (
    MultimodalToolWearDataset,
    SensorStandardizer,
    generate_synthetic_multimodal_dataset,
    split_tools_grouped,
)
from data.temporal_index import TemporalCrossModalIndex, load_visual_frame


@pytest.fixture(scope="module")
def synthetic_root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    base = tmp_path_factory.mktemp("nonastreda_synth")
    return generate_synthetic_multimodal_dataset(
        base,
        num_tools=5,
        samples_per_tool=6,
        image_size=64,
        num_sensor_samples=2000,
        include_missing_visual=True,
        seed=123,
    )


def test_index_build_and_missing_visual(synthetic_root: Path) -> None:
    idx = TemporalCrossModalIndex.from_dataset_root(
        synthetic_root, window_samples=512, sensor_fs=1000.0, visual_modality="tool"
    )
    summary = idx.summary()
    assert summary["num_samples"] == 30
    assert summary["num_tools"] == 5
    assert "T1R6B1" in summary["missing_visual_samples"]
    assert idx.samples["T1R6B1"].has_visual is False
    assert set(summary["label_counts"].keys()) == {"sharp", "used", "dulled"}


def test_query_by_time_range_alignment(synthetic_root: Path) -> None:
    idx = TemporalCrossModalIndex.from_dataset_root(
        synthetic_root, window_samples=512, sensor_fs=1000.0
    )
    res = idx.query_by_time_range(
        "T1R1B1",
        t_start=0.4,
        t_end=1.4,
        step_s=0.25,
        include_sensor_records=True,
        load_images=True,
        target_size=128,
        expected_channels=3,
        norm_mode="imagenet",
    )
    assert len(res.aligned_samples) == 5
    assert res.sensor_timestamps is not None and res.sensor_records is not None
    assert res.sensor_records.shape[0] == 3
    for sample in res.aligned_samples:
        assert sample.sensor_window.shape == (3, 512)
        assert sample.image is not None and sample.image.shape == (3, 128, 128)
        assert np.allclose(sample.modality_mask, [1.0, 1.0])


def test_query_at_timestamp_boundary_lag_and_missing(synthetic_root: Path) -> None:
    idx = TemporalCrossModalIndex.from_dataset_root(
        synthetic_root, window_samples=512, sensor_fs=1000.0
    )
    s0 = idx.query_at_timestamp("T1R1B1", timestamp_s=0.0, load_image=False)
    assert s0.sensor_window.shape == (3, 512)
    assert 0.45 <= s0.valid_ratio <= 0.55

    w_no_lag, s1, e1, _ = idx.get_sensor_window("T1R1B1", center_t_s=1.0, lag_offset_s=0.0)
    w_lag, s2, e2, _ = idx.get_sensor_window("T1R1B1", center_t_s=1.0, lag_offset_s=0.2)
    assert abs((s2 - s1) - 0.2) < 0.005
    assert abs((e2 - e1) - 0.2) < 0.005
    assert not np.allclose(w_no_lag, w_lag)

    s_miss = idx.query_at_timestamp("T1R6B1", timestamp_s=1.0, load_image=True)
    assert s_miss.image is None
    assert np.allclose(s_miss.modality_mask, [1.0, 0.0])


def test_high_res_rgb_resize_and_crop(tmp_path: Path) -> None:
    arr = np.random.default_rng(7).integers(0, 256, size=(1000, 1600, 3), dtype=np.uint8)
    p = tmp_path / "sample.jpg"
    Image.fromarray(arr, mode="RGB").save(p)

    t_resize = load_visual_frame(p, target_size=512, resize_mode="resize", expected_channels=3, norm_mode="imagenet")
    t_crop = load_visual_frame(p, target_size=512, resize_mode="center_crop", expected_channels=3, norm_mode="zero_one")
    assert t_resize.shape == (3, 512, 512)
    assert t_crop.shape == (3, 512, 512)
    assert float(t_crop.min()) >= 0.0 and float(t_crop.max()) <= 1.0


def test_tool_grouped_split_zero_leakage(synthetic_root: Path) -> None:
    idx = TemporalCrossModalIndex.from_dataset_root(synthetic_root)
    splits = split_tools_grouped(idx, split_ratios=(0.60, 0.20, 0.20), seed=42)
    t_tr = {idx.samples[s].tool_id for s in splits["train"]}
    t_va = {idx.samples[s].tool_id for s in splits["val"]}
    t_te = {idx.samples[s].tool_id for s in splits["test"]}
    assert t_tr and t_va and t_te
    assert t_tr.isdisjoint(t_va) and t_tr.isdisjoint(t_te) and t_va.isdisjoint(t_te)
    assert len(t_tr | t_va | t_te) == 5


def test_json_roundtrip_and_dataset_item(synthetic_root: Path, tmp_path: Path) -> None:
    idx = TemporalCrossModalIndex.from_dataset_root(synthetic_root)
    cache = tmp_path / "temporal_index.json"
    idx.save_json(cache)

    raw_text = cache.read_text(encoding="utf-8")
    assert str(synthetic_root) not in raw_text

    loaded = TemporalCrossModalIndex.load_json(cache, dataset_root=synthetic_root)
    assert loaded.summary() == idx.summary()

    splits = split_tools_grouped(loaded, seed=42)
    scaler = SensorStandardizer.fit(loaded, splits["train"])
    ds = MultimodalToolWearDataset(
        loaded, splits["train"], standardizer=scaler, is_train=True, windows_per_sample=2, image_size=64, image_channels=3
    )
    assert len(ds) == len(splits["train"]) * 2
    item = ds[0]
    assert item["sensor"].shape == (3, 512)
    assert item["image"].shape == (3, 64, 64)
    assert item["modality_mask"].shape == (2,)
    assert item["label"].item() in (0, 1, 2)
