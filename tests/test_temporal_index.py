"""Unit tests for BotFails-Industrial temporal index, RGB preprocessing, and stratified episode split."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from data.dataset import (
    MultimodalAnomalyDataset,
    SensorStandardizer,
    generate_synthetic_multimodal_dataset,
    split_episodes_grouped,
)
from data.temporal_index import TemporalCrossModalIndex, load_visual_frame


@pytest.fixture(scope="module")
def synthetic_root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    base = tmp_path_factory.mktemp("botfails_synth")
    return generate_synthetic_multimodal_dataset(
        base,
        num_episodes=12,
        frames_per_episode=180,
        frame_stride=6,
        image_size=64,
        sensor_channels=12,
        sensor_fs=30.0,
        include_missing_visual=True,
        seed=123,
    )


def test_index_build_and_missing_visual(synthetic_root: Path) -> None:
    idx = TemporalCrossModalIndex.from_dataset_root(
        synthetic_root, window_samples=64, sensor_fs=30.0
    )
    summary = idx.summary()
    assert summary["num_episodes"] == 12
    assert len(summary["missing_visual_episodes"]) == 1
    miss_eid = summary["missing_visual_episodes"][0]
    assert idx.episodes[miss_eid].has_visual is False
    assert set(summary["label_counts"].keys()) == {"normal", "anomaly"}
    assert summary["label_counts"]["normal"] > 0
    assert summary["label_counts"]["anomaly"] > 0


def test_query_by_time_range_alignment(synthetic_root: Path) -> None:
    idx = TemporalCrossModalIndex.from_dataset_root(
        synthetic_root, window_samples=64, sensor_fs=30.0
    )
    eid = "industrial_soldering_ep001"
    res = idx.query_by_time_range(
        eid,
        t_start=0.5,
        t_end=4.5,
        include_sensor_records=True,
        load_images=True,
        target_size=128,
        expected_channels=3,
        norm_mode="imagenet",
    )
    assert len(res.aligned_samples) > 10
    assert res.sensor_timestamps is not None and res.sensor_records is not None
    assert res.sensor_records.shape[0] == 12
    for sample in res.aligned_samples:
        assert sample.sensor_window.shape == (12, 64)
        assert sample.image is not None and sample.image.shape == (3, 128, 128)
        assert sample.label_id in (0, 1)
        assert np.allclose(sample.modality_mask, [1.0, 1.0])


def test_query_at_timestamp_boundary_lag_and_missing(synthetic_root: Path) -> None:
    idx = TemporalCrossModalIndex.from_dataset_root(
        synthetic_root, window_samples=64, sensor_fs=30.0
    )
    eid = "industrial_soldering_ep001"
    s0 = idx.query_at_timestamp(eid, timestamp_s=0.0, load_image=False)
    assert s0.sensor_window.shape == (12, 64)
    assert 0.45 <= s0.valid_ratio <= 0.55

    w_no_lag, s1, e1, _ = idx.get_sensor_window(eid, center_t_s=2.0, lag_offset_s=0.0)
    w_lag, s2, e2, _ = idx.get_sensor_window(eid, center_t_s=2.0, lag_offset_s=0.5)
    assert abs((s2 - s1) - 0.5) < 0.05
    assert abs((e2 - e1) - 0.5) < 0.05
    assert not np.allclose(w_no_lag, w_lag)

    miss_eid = idx.summary()["missing_visual_episodes"][0]
    s_miss = idx.query_at_timestamp(miss_eid, timestamp_s=2.0, load_image=True)
    assert s_miss.image is None
    assert np.allclose(s_miss.modality_mask, [1.0, 0.0])


def test_high_res_rgb_resize_and_crop(tmp_path: Path) -> None:
    arr = np.random.default_rng(7).integers(0, 256, size=(480, 640, 3), dtype=np.uint8)
    p = tmp_path / "sample.jpg"
    Image.fromarray(arr, mode="RGB").save(p)

    t_resize = load_visual_frame(p, target_size=512, resize_mode="resize", expected_channels=3, norm_mode="imagenet")
    t_crop = load_visual_frame(p, target_size=512, resize_mode="center_crop", expected_channels=3, norm_mode="zero_one")
    assert t_resize.shape == (3, 512, 512)
    assert t_crop.shape == (3, 512, 512)
    assert float(t_crop.min()) >= 0.0 and float(t_crop.max()) <= 1.0


def test_episode_grouped_split_zero_leakage(synthetic_root: Path) -> None:
    idx = TemporalCrossModalIndex.from_dataset_root(synthetic_root)
    splits = split_episodes_grouped(idx, split_ratios=(0.70, 0.15, 0.15), seed=42)
    e_tr = set(splits["train"])
    e_va = set(splits["val"])
    e_te = set(splits["test"])
    assert e_tr and e_va and e_te
    assert e_tr.isdisjoint(e_va) and e_tr.isdisjoint(e_te) and e_va.isdisjoint(e_te)
    assert len(e_tr | e_va | e_te) == 12


def test_json_roundtrip_and_dataset_item(synthetic_root: Path, tmp_path: Path) -> None:
    idx = TemporalCrossModalIndex.from_dataset_root(synthetic_root)
    cache = tmp_path / "temporal_index.json"
    idx.save_json(cache)

    raw_text = cache.read_text(encoding="utf-8")
    assert str(synthetic_root) not in raw_text

    loaded = TemporalCrossModalIndex.load_json(cache, dataset_root=synthetic_root)
    assert loaded.summary() == idx.summary()

    splits = split_episodes_grouped(loaded, seed=42)
    scaler = SensorStandardizer.fit(loaded, splits["train"])
    assert scaler.mean.shape == (12, 1)
    ds = MultimodalAnomalyDataset(
        loaded, splits["train"], standardizer=scaler, is_train=True, image_size=64, image_channels=3
    )
    assert len(ds) > 0
    item = ds[0]
    assert item["sensor"].shape == (12, 64)
    assert item["image"].shape == (3, 64, 64)
    assert item["modality_mask"].shape == (2,)
    assert item["label"].item() in (0, 1)
