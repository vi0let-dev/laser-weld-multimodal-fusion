"""Training CLI entry point for BotFails-Industrial binary multimodal fusion.

Supports ``--fast_dev_run`` (smoke testing), ``--resume`` checkpoint continuation,
``--synthetic`` isomorphic mini-dataset generation, and visual backbone / resolution
overrides (``--image_size``, ``--visual_backbone``, ``--pretrained_visual``).
"""

from __future__ import annotations

import argparse
import contextlib
import datetime
import json
import sys
from pathlib import Path
from typing import Any, Dict, Iterator, TextIO

import yaml
from torch.utils.data import DataLoader

from data.dataset import (
    MultimodalAnomalyDataset,
    SensorStandardizer,
    generate_synthetic_multimodal_dataset,
    split_episodes_grouped,
)
from data.temporal_index import TemporalCrossModalIndex
from engine.trainer import Trainer, resolve_device, seed_everything
from models import build_model, count_parameters


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train DR-QGateNet or unimodal baselines (sensor_only / image_only)."
    )
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--data_root", type=str, default=None)
    parser.add_argument("--index_cache", type=str, default=None)
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        choices=["sensor_only", "image_only", "dr_qgate_net"],
    )
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--image_size", type=int, default=None)
    parser.add_argument(
        "--visual_backbone",
        type=str,
        default=None,
        choices=["custom_hr", "custom_32", "mobilenetv3_large", "convnext_atto"],
    )
    parser.add_argument("--pretrained_visual", action="store_true")
    parser.add_argument("--device", type=str, default=None, choices=["auto", "cuda", "cpu"])
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--resume", type=str, default=None)
    parser.add_argument(
        "--fast_dev_run",
        action="store_true",
        help="Run at most 2 batches per epoch for rapid smoke verification.",
    )
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Generate a tiny isomorphic synthetic dataset if data_root is absent.",
    )
    parser.add_argument("--drop_image_prob", type=float, default=None)
    parser.add_argument("--sensor_noise_std", type=float, default=None)
    return parser.parse_args()


def _apply_overrides(cfg: Dict[str, Any], args: argparse.Namespace) -> Dict[str, Any]:
    if args.data_root is not None:
        cfg["data"]["data_root"] = args.data_root
    if args.index_cache is not None:
        cfg["data"]["index_cache_path"] = args.index_cache
    if args.output_dir is not None:
        cfg["output_dir"] = args.output_dir
    if args.model is not None:
        cfg["model"]["name"] = args.model
    if args.epochs is not None:
        cfg["train"]["epochs"] = args.epochs
    elif args.fast_dev_run and args.resume is None:
        cfg["train"]["epochs"] = 1
    if args.batch_size is not None:
        cfg["train"]["batch_size"] = args.batch_size
    if args.lr is not None:
        cfg["train"]["lr"] = args.lr
    if args.image_size is not None:
        cfg["data"]["image_size"] = int(args.image_size)
        cfg["model"]["image_size"] = int(args.image_size)
    if args.visual_backbone is not None:
        cfg["model"]["visual_backbone"] = args.visual_backbone
    if args.pretrained_visual:
        cfg["model"]["pretrained_visual"] = True
    if args.device is not None:
        cfg["device"] = args.device
    if args.seed is not None:
        cfg["seed"] = args.seed
    if args.drop_image_prob is not None:
        cfg["data"]["drop_image_prob"] = args.drop_image_prob
    if args.sensor_noise_std is not None:
        cfg["data"]["sensor_noise_std"] = args.sensor_noise_std
    if "window_samples" not in cfg["model"]:
        cfg["model"]["window_samples"] = int(cfg["data"].get("window_samples", 64))
    return cfg


class _TeeStream:
    """Write console output simultaneously to the original stream and a log file."""

    def __init__(self, stream: TextIO, log_fh: TextIO) -> None:
        self._stream = stream
        self._log_fh = log_fh

    @property
    def encoding(self) -> str:
        return getattr(self._stream, "encoding", "utf-8")

    def write(self, data: str) -> int:
        res = self._stream.write(data)
        self._log_fh.write(data)
        if "\n" in data:
            self._log_fh.flush()
        return res

    def flush(self) -> None:
        self._stream.flush()
        self._log_fh.flush()

    def isatty(self) -> bool:
        return bool(getattr(self._stream, "isatty", lambda: False)())


@contextlib.contextmanager
def _tee_output_to_file(log_path: Path) -> Iterator[None]:
    """Append stdout and stderr to ``log_path`` while preserving live console output."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    orig_out, orig_err = sys.stdout, sys.stderr
    with log_path.open("a", encoding="utf-8", buffering=1) as log_fh:
        sys.stdout = _TeeStream(orig_out, log_fh)  # type: ignore[assignment]
        sys.stderr = _TeeStream(orig_err, log_fh)  # type: ignore[assignment]
        try:
            yield
        finally:
            sys.stdout.flush()
            sys.stderr.flush()
            sys.stdout = orig_out
            sys.stderr = orig_err


def _split_frame_stats(ds: MultimodalAnomalyDataset) -> Dict[str, Any]:
    n = len(ds.entries)
    pos = sum(1 for e in ds.entries if e.label_id == 1)
    return {"frames": n, "normal": n - pos, "anomaly": pos, "anomaly_ratio": round(pos / max(n, 1), 4)}


def _compute_class_weights(
    ds: MultimodalAnomalyDataset,
    num_classes: int,
    power: float = 0.75,
) -> list[float]:
    counts = [0] * num_classes
    for e in ds.entries:
        if 0 <= e.label_id < num_classes:
            counts[e.label_id] += 1
    total = float(sum(counts))
    if total <= 0 or any(c == 0 for c in counts):
        return [1.0] * num_classes
    raw = [(total / (num_classes * float(c))) ** float(power) for c in counts]
    mean_w = sum(raw) / float(len(raw))
    return [round(w / max(mean_w, 1e-12), 6) for w in raw]


def main() -> None:
    args = parse_args()
    with open(args.config, "r", encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    cfg = _apply_overrides(cfg, args)

    seed = int(cfg.get("seed", 42))
    seed_everything(seed)
    device = resolve_device(cfg.get("device", "auto"))

    output_dir = Path(cfg["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    with _tee_output_to_file(output_dir / "train.log"):
        now_utc = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
        print("=" * 72)
        print(
            f"[session] started_utc={now_utc} | model={cfg['model']['name']} | "
            f"device={device} | resume={args.resume}"
        )
        print(f"[session] argv={' '.join(sys.argv)}")
        print("=" * 72)

        dcfg = cfg["data"]
        data_root = Path(dcfg["data_root"])
        if args.synthetic and not (data_root / "extracted").is_dir():
            print(f"[train] Generating synthetic BotFails-format dataset at: {data_root}")
            generate_synthetic_multimodal_dataset(
                data_root,
                num_episodes=12,
                frames_per_episode=180,
                frame_stride=int(dcfg.get("frame_stride", 6)),
                image_size=64,
                sensor_channels=int(cfg["model"].get("sensor_channels", 12)),
                sensor_fs=float(dcfg.get("sensor_fs", 30.0)),
                seed=seed,
            )

        index_cache = Path(dcfg["index_cache_path"])
        max_cached_episodes = dcfg.get("max_cached_episodes", None)
        cache_images = bool(dcfg.get("cache_images", False))
        image_size = dcfg.get("image_size", cfg["model"].get("image_size", 512))
        image_channels = int(cfg["model"].get("image_channels", 3))
        resize_mode = str(dcfg.get("resize_mode", "resize"))
        image_norm_mode = str(dcfg.get("image_norm_mode", "imagenet"))

        if args.index_cache is not None and index_cache.is_file():
            index = TemporalCrossModalIndex.load_json(
                index_cache, dataset_root=data_root, max_cached_episodes=max_cached_episodes
            )
        else:
            index = TemporalCrossModalIndex.from_dataset_root(
                dataset_root=data_root,
                window_samples=int(dcfg["window_samples"]),
                sensor_fs=float(dcfg["sensor_fs"]),
                lag_offset_s=float(dcfg["lag_offset_s"]),
                max_cached_episodes=max_cached_episodes,
            )

        splits = split_episodes_grouped(
            index,
            split_ratios=tuple(dcfg.get("split_ratios", (0.70, 0.15, 0.15))),
            seed=seed,
        )
        task_episode_splits: Dict[str, Dict[str, int]] = {}
        for split_name, eids in splits.items():
            counts: Dict[str, int] = {}
            for eid in eids:
                t = index.episodes[eid].task_name
                counts[t] = counts.get(t, 0) + 1
            task_episode_splits[split_name] = dict(sorted(counts.items()))

        standardizer = SensorStandardizer.fit(index, splits["train"])
        scale_range = tuple(dcfg.get("sensor_aug_scale_range", (0.92, 1.08)))
        contrast_range = tuple(dcfg.get("image_aug_contrast_range", (0.85, 1.15)))
        cutout_scale = tuple(dcfg.get("image_aug_cutout_scale", (0.04, 0.16)))
        train_ds = MultimodalAnomalyDataset(
            index=index,
            episode_ids=splits["train"],
            standardizer=standardizer,
            is_train=True,
            sensor_aug_noise_std=float(dcfg.get("sensor_aug_noise_std", 0.03)),
            sensor_aug_scale_range=(float(scale_range[0]), float(scale_range[1])),
            sensor_aug_time_mask_prob=float(dcfg.get("sensor_aug_time_mask_prob", 0.0)),
            sensor_aug_time_mask_max_len=int(dcfg.get("sensor_aug_time_mask_max_len", 0)),
            image_aug_noise_std=float(dcfg.get("image_aug_noise_std", 0.03)),
            image_aug_max_shift=int(dcfg.get("image_aug_max_shift", 12)),
            image_aug_brightness_std=float(dcfg.get("image_aug_brightness_std", 0.0)),
            image_aug_contrast_range=(float(contrast_range[0]), float(contrast_range[1])),
            image_aug_cutout_prob=float(dcfg.get("image_aug_cutout_prob", 0.0)),
            image_aug_cutout_scale=(float(cutout_scale[0]), float(cutout_scale[1])),
            cache_images=cache_images,
            image_size=image_size,
            image_channels=image_channels,
            resize_mode=resize_mode,
            image_norm_mode=image_norm_mode,
            seed=seed,
        )
        val_ds = MultimodalAnomalyDataset(
            index=index,
            episode_ids=splits["val"],
            standardizer=standardizer,
            is_train=False,
            drop_image_prob=float(dcfg.get("drop_image_prob", 0.0)),
            sensor_noise_std=float(dcfg.get("sensor_noise_std", 0.0)),
            cache_images=cache_images,
            image_size=image_size,
            image_channels=image_channels,
            resize_mode=resize_mode,
            image_norm_mode=image_norm_mode,
            seed=seed + 1,
        )
        test_ds = MultimodalAnomalyDataset(
            index=index,
            episode_ids=splits["test"],
            standardizer=standardizer,
            is_train=False,
            drop_image_prob=float(dcfg.get("drop_image_prob", 0.0)),
            sensor_noise_std=float(dcfg.get("sensor_noise_std", 0.0)),
            cache_images=cache_images,
            image_size=image_size,
            image_channels=image_channels,
            resize_mode=resize_mode,
            image_norm_mode=image_norm_mode,
            seed=seed + 2,
        )

        print(f"[data] Index summary: {index.summary()}")
        print(f"[data] Episode splits per task (zero leakage): {task_episode_splits}")
        print(
            f"[data] Frame stats: train={_split_frame_stats(train_ds)} | "
            f"val={_split_frame_stats(val_ds)} | test={_split_frame_stats(test_ds)}"
        )

        batch_size = int(cfg["train"]["batch_size"])
        num_workers = int(dcfg.get("num_workers", 2))
        pin_memory = device.type == "cuda"
        persistent = num_workers > 0
        train_loader = DataLoader(
            train_ds,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=pin_memory,
            persistent_workers=persistent,
            drop_last=False,
        )
        val_loader = DataLoader(
            val_ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
            persistent_workers=persistent,
        )
        test_loader = DataLoader(
            test_ds,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
            pin_memory=pin_memory,
            persistent_workers=persistent,
        )

        model = build_model(cfg)
        params = count_parameters(model)
        print(
            f"[model] name={cfg['model']['name']} | backbone={cfg['model'].get('visual_backbone')} | "
            f"image_size={image_size} | window={cfg['model'].get('window_samples')} | "
            f"device={device} | params_total={params['total']:,} | trainable={params['trainable']:,}"
        )

        with (output_dir / "resolved_config.yaml").open("w", encoding="utf-8") as fh:
            yaml.safe_dump(cfg, fh, sort_keys=False, allow_unicode=True)
        with (output_dir / "splits.json").open("w", encoding="utf-8") as fh:
            json.dump(
                {
                    "task_episode_splits": task_episode_splits,
                    "episode_splits": splits,
                    "frame_stats": {
                        "train": _split_frame_stats(train_ds),
                        "val": _split_frame_stats(val_ds),
                        "test": _split_frame_stats(test_ds),
                    },
                },
                fh,
                indent=2,
            )

        class_weights = None
        if bool(cfg["train"].get("use_class_weights", True)):
            class_weights = _compute_class_weights(
                train_ds,
                num_classes=int(cfg["model"]["num_classes"]),
                power=float(cfg["train"].get("class_weight_power", 0.75)),
            )
            print(f"[loss] Using class_weights={class_weights} (power={cfg['train'].get('class_weight_power', 0.75)})")

        trainer = Trainer(
            model=model,
            cfg=cfg,
            device=device,
            output_dir=output_dir,
            standardizer=standardizer,
            class_weights=class_weights,
        )
        if args.resume:
            trainer.load_checkpoint(args.resume)

        target_epochs = int(cfg["train"]["epochs"])
        summary = trainer.fit(
            train_loader=train_loader,
            val_loader=val_loader,
            test_loader=test_loader if len(test_ds) > 0 else None,
            fast_dev_run=args.fast_dev_run,
            target_epochs=target_epochs,
        )
        print(f"[done] Summary: {json.dumps(summary, ensure_ascii=False)}")


if __name__ == "__main__":
    main()
