"""Inference CLI supporting time-range queries, single-timestamp prediction, and ONNX export."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import yaml

from data.dataset import SensorStandardizer
from data.temporal_index import (
    TemporalCrossModalIndex,
    _read_sensor_array,
    load_visual_frame,
)
from engine.metrics import apply_temporal_smoothing
from engine.onnx_export import export_model_to_onnx
from engine.trainer import resolve_device
from models import build_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run multimodal inference and/or ONNX export.")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--data_root", type=str, default=None)
    parser.add_argument("--index_cache", type=str, default=None)
    parser.add_argument("--device", type=str, default=None, choices=["auto", "cuda", "cpu"])
    parser.add_argument("--mode", type=str, default="range", choices=["range", "single"])
    parser.add_argument("--episode_id", type=str, default=None)
    parser.add_argument("--sample_id", type=str, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--t_start", type=float, default=None)
    parser.add_argument("--t_end", type=float, default=None)
    parser.add_argument("--step_s", type=float, default=None)
    parser.add_argument("--timestamp", type=float, default=None)
    parser.add_argument("--sensor_file", type=str, default=None)
    parser.add_argument("--image_path", type=str, default=None)
    parser.add_argument("--drop_image", action="store_true")
    parser.add_argument(
        "--smooth_window",
        type=int,
        default=3,
        help="Rolling median window size for range-mode probability smoothing (<=1 disables).",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Optional binary decision threshold override (defaults to checkpoint calibrated value).",
    )
    parser.add_argument("--out_json", type=str, default=None)
    parser.add_argument("--export_onnx", type=str, default=None)
    return parser.parse_args()


def _load_model_and_scaler(
    ckpt_path: Path,
    fallback_cfg: Dict[str, Any],
    device: torch.device,
) -> tuple[torch.nn.Module, Dict[str, Any], Optional[SensorStandardizer], List[str], float, float]:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ckpt.get("cfg") or fallback_cfg
    model = build_model(cfg).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    scaler = (
        SensorStandardizer.from_dict(ckpt["standardizer"])
        if ckpt.get("standardizer") is not None
        else None
    )
    label_names = list(
        ckpt.get("label_names")
        or cfg.get("train", {}).get("label_names", ["normal", "anomaly"])
    )
    temperature = float(ckpt.get("temperature", 1.0))
    decision_threshold = float(ckpt.get("decision_threshold", 0.5))
    return model, cfg, scaler, label_names, temperature, decision_threshold


def _predict_batch(
    model: torch.nn.Module,
    sensor_batch: np.ndarray,
    image_batch: np.ndarray,
    mask_batch: np.ndarray,
    device: torch.device,
    temperature: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    temp = max(float(temperature), 1e-6)
    with torch.no_grad():
        out = model(
            sensor=torch.from_numpy(sensor_batch).to(device),
            image=torch.from_numpy(image_batch).to(device),
            modality_mask=torch.from_numpy(mask_batch).to(device),
        )
        probs = torch.softmax(out["logits"].float() / temp, dim=-1).cpu().numpy()
        weights = out["modality_weights"].float().cpu().numpy()
    return probs, weights


def _window_from_file(
    sensor_path: Path,
    window_samples: int,
    sensor_fs: float,
    expected_channels: int = 12,
    center_t_s: Optional[float] = None,
) -> tuple[np.ndarray, float, float]:
    sensor = _read_sensor_array(sensor_path, expected_channels=expected_channels)
    n = int(sensor.shape[1])
    idx_c = n // 2 if center_t_s is None else max(0, min(n - 1, int(round(center_t_s * sensor_fs))))
    half_l = window_samples // 2
    half_r = window_samples - half_l
    raw_s, raw_e = idx_c - half_l, idx_c + half_r
    v_s, v_e = max(0, raw_s), min(n, raw_e)
    sl = sensor[:, v_s:v_e]
    pad_l, pad_r = v_s - raw_s, raw_e - v_e
    if pad_l > 0 or pad_r > 0:
        sl = np.pad(sl, ((0, 0), (pad_l, pad_r)), mode="edge")
    return sl.astype(np.float32), float(v_s / sensor_fs), float((v_e - 1) / sensor_fs)


def _load_index(args: argparse.Namespace, data_root: Path, dcfg: Dict[str, Any]) -> TemporalCrossModalIndex:
    if args.index_cache is not None and Path(args.index_cache).is_file():
        return TemporalCrossModalIndex.load_json(args.index_cache, dataset_root=data_root)
    return TemporalCrossModalIndex.from_dataset_root(
        dataset_root=data_root,
        window_samples=int(dcfg["window_samples"]),
        sensor_fs=float(dcfg["sensor_fs"]),
        lag_offset_s=float(dcfg.get("lag_offset_s", 0.0)),
    )


def main() -> None:
    args = parse_args()
    with open(args.config, "r", encoding="utf-8") as fh:
        base_cfg = yaml.safe_load(fh)

    device = resolve_device(args.device or base_cfg.get("device", "auto"))
    model, cfg, scaler, label_names, temperature, ckpt_threshold = _load_model_and_scaler(
        Path(args.checkpoint), base_cfg, device
    )
    threshold = float(ckpt_threshold if args.threshold is None else args.threshold)
    smooth_window = int(args.smooth_window)
    dcfg = cfg["data"]
    mcfg = cfg["model"]
    ocfg = cfg.get("onnx", {})
    data_root = Path(args.data_root or dcfg["data_root"])
    window_samples = int(dcfg["window_samples"])
    sensor_fs = float(dcfg["sensor_fs"])
    sensor_ch = int(mcfg.get("sensor_channels", 12))
    img_size = int(mcfg.get("image_size", dcfg.get("image_size", 512)))
    img_ch = int(mcfg.get("image_channels", 3))
    resize_mode = str(dcfg.get("resize_mode", "resize"))
    image_norm_mode = str(dcfg.get("image_norm_mode", "imagenet"))

    episode_id = args.episode_id or args.sample_id

    result: Dict[str, Any] = {
        "mode": args.mode,
        "checkpoint": args.checkpoint,
        "model_name": mcfg["name"],
        "visual_backbone": mcfg.get("visual_backbone", "custom_hr"),
        "image_size": img_size,
        "temperature": round(temperature, 6),
        "decision_threshold": round(threshold, 4),
        "smooth_window": smooth_window if args.mode == "range" else 1,
    }

    if args.mode == "range":
        if not episode_id or args.t_start is None or args.t_end is None:
            raise ValueError("--mode range requires --episode_id, --t_start, and --t_end.")
        index = _load_index(args, data_root, dcfg)
        qr = index.query_by_time_range(
            episode_id,
            t_start=args.t_start,
            t_end=args.t_end,
            step_s=args.step_s,
            include_sensor_records=True,
            load_images=True,
            drop_image=args.drop_image,
            target_size=img_size,
            resize_mode=resize_mode,
            expected_channels=img_ch,
            norm_mode=image_norm_mode,
        )
        predictions: List[Dict[str, Any]] = []
        if qr.aligned_samples:
            sensors = [
                scaler.transform(s.sensor_window) if scaler else s.sensor_window
                for s in qr.aligned_samples
            ]
            images = [
                s.image
                if s.image is not None
                else np.zeros((img_ch, img_size, img_size), np.float32)
                for s in qr.aligned_samples
            ]
            masks = [s.modality_mask for s in qr.aligned_samples]
            probs, weights = _predict_batch(
                model,
                np.stack(sensors, axis=0),
                np.stack(images, axis=0),
                np.stack(masks, axis=0),
                device=device,
                temperature=temperature,
            )
            if smooth_window >= 3 and len(probs) >= smooth_window:
                probs = apply_temporal_smoothing(probs, window=smooth_window)
            for i, s in enumerate(qr.aligned_samples):
                pred_id = (
                    int(probs[i, 1] >= threshold)
                    if len(label_names) == 2
                    else int(np.argmax(probs[i]))
                )
                predictions.append(
                    {
                        "frame_index": int(s.frame_index),
                        "timestamp_s": round(s.query_timestamp_s, 6),
                        "image_path": s.image_path if s.image is not None else None,
                        "sensor_window_t_range": [
                            round(s.sensor_window_start_s, 6),
                            round(s.sensor_window_end_s, 6),
                        ],
                        "modality_mask": [float(x) for x in s.modality_mask],
                        "modality_weights": [round(float(x), 6) for x in weights[i]],
                        "pred_id": pred_id,
                        "pred_label": label_names[pred_id],
                        "probabilities": {
                            label_names[c]: round(float(probs[i, c]), 6)
                            for c in range(len(label_names))
                        },
                        "gt_label": s.label_name,
                    }
                )
        result.update(
            {
                "episode_id": episode_id,
                "task_name": qr.record.task_name,
                "t_start": qr.t_start,
                "t_end": qr.t_end,
                "step_s": args.step_s,
                "num_sensor_records": (
                    int(qr.sensor_records.shape[1]) if qr.sensor_records is not None else 0
                ),
                "num_frames": len(predictions),
                "predictions": predictions,
            }
        )

    else:  # single mode
        if args.sensor_file is not None:
            sw_raw, win_s, win_e = _window_from_file(
                Path(args.sensor_file),
                window_samples=window_samples,
                sensor_fs=sensor_fs,
                expected_channels=sensor_ch,
                center_t_s=args.timestamp,
            )
            if (not args.drop_image) and args.image_path and Path(args.image_path).is_file():
                img = load_visual_frame(
                    args.image_path,
                    normalize=True,
                    target_size=img_size,
                    resize_mode=resize_mode,
                    expected_channels=img_ch,
                    norm_mode=image_norm_mode,
                )
                mask = np.array([1.0, 1.0], dtype=np.float32)
                img_path_out: Optional[str] = args.image_path
            else:
                img = np.zeros((img_ch, img_size, img_size), dtype=np.float32)
                mask = np.array([1.0, 0.0], dtype=np.float32)
                img_path_out = None
            sw = scaler.transform(sw_raw) if scaler else sw_raw
            probs, weights = _predict_batch(
                model, sw[None, ...], img[None, ...], mask[None, ...], device=device, temperature=temperature
            )
            pred_id = (
                int(probs[0, 1] >= threshold)
                if len(label_names) == 2
                else int(np.argmax(probs[0]))
            )
            result["prediction"] = {
                "sensor_file": args.sensor_file,
                "image_path": img_path_out,
                "sensor_window_t_range": [round(win_s, 6), round(win_e, 6)],
                "modality_mask": [float(x) for x in mask],
                "modality_weights": [round(float(x), 6) for x in weights[0]],
                "pred_id": pred_id,
                "pred_label": label_names[pred_id],
                "probabilities": {
                    label_names[c]: round(float(probs[0, c]), 6) for c in range(len(label_names))
                },
            }
        else:
            if not episode_id or args.timestamp is None:
                raise ValueError(
                    "--mode single requires either (--episode_id and --timestamp) or --sensor_file."
                )
            index = _load_index(args, data_root, dcfg)
            sample = index.query_at_timestamp(
                episode_id,
                timestamp_s=args.timestamp,
                load_image=True,
                drop_image=args.drop_image,
                target_size=img_size,
                resize_mode=resize_mode,
                expected_channels=img_ch,
                norm_mode=image_norm_mode,
            )
            sw = scaler.transform(sample.sensor_window) if scaler else sample.sensor_window
            img = (
                sample.image
                if sample.image is not None
                else np.zeros((img_ch, img_size, img_size), dtype=np.float32)
            )
            probs, weights = _predict_batch(
                model, sw[None, ...], img[None, ...], sample.modality_mask[None, ...], device=device, temperature=temperature
            )
            pred_id = (
                int(probs[0, 1] >= threshold)
                if len(label_names) == 2
                else int(np.argmax(probs[0]))
            )
            result["prediction"] = {
                "episode_id": episode_id,
                "frame_index": int(sample.frame_index),
                "query_timestamp_s": args.timestamp,
                "image_path": sample.image_path if sample.image is not None else None,
                "sensor_window_t_range": [
                    round(sample.sensor_window_start_s, 6),
                    round(sample.sensor_window_end_s, 6),
                ],
                "valid_ratio": round(sample.valid_ratio, 4),
                "modality_mask": [float(x) for x in sample.modality_mask],
                "modality_weights": [round(float(x), 6) for x in weights[0]],
                "pred_id": pred_id,
                "pred_label": label_names[pred_id],
                "probabilities": {
                    label_names[c]: round(float(probs[0, c]), 6) for c in range(len(label_names))
                },
                "gt_label": sample.label_name,
            }

    if args.export_onnx:
        onnx_info = export_model_to_onnx(
            model=model,
            output_path=args.export_onnx,
            sensor_shape=(1, sensor_ch, window_samples),
            image_shape=(1, img_ch, img_size, img_size),
            opset_version=int(ocfg.get("opset_version", 17)),
            tolerance=float(ocfg.get("tolerance", 1e-4)),
        )
        result["onnx_export"] = onnx_info

    text = json.dumps(result, indent=2, ensure_ascii=False)
    if args.out_json:
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
