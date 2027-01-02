"""Model factory and parameter counting utilities."""

from __future__ import annotations

from typing import Any, Dict

import torch.nn as nn

from models.baselines import ImageOnlyNet, SensorOnlyNet
from models.dr_qgate_net import DRQGateNet


def build_model(cfg: Dict[str, Any]) -> nn.Module:
    """Instantiate DR-QGateNet or unimodal baseline (sensor_only / image_only)."""
    mcfg = cfg["model"] if "model" in cfg else cfg
    dcfg = cfg.get("data", {}) if "model" in cfg else {}
    name = str(mcfg.get("name", "dr_qgate_net")).strip().lower()
    sensor_channels = int(mcfg.get("sensor_channels", 12))
    window_samples = int(mcfg.get("window_samples", dcfg.get("window_samples", 64)))
    aux_image_channels = int(mcfg.get("aux_image_channels", 3))

    common_kwargs = dict(
        embed_dim=int(mcfg.get("embed_dim", 128)),
        num_classes=int(mcfg.get("num_classes", 2)),
        dropout=float(mcfg.get("dropout", 0.15)),
        drop_path=float(mcfg.get("drop_path", 0.10)),
    )

    if name == "sensor_only":
        return SensorOnlyNet(
            sensor_channels=sensor_channels,
            window_samples=window_samples,
            use_dual_scale=bool(mcfg.get("use_dual_scale", True)),
            **common_kwargs,
        )
    if name == "image_only":
        return ImageOnlyNet(
            image_channels=int(mcfg.get("image_channels", 3)),
            aux_image_channels=aux_image_channels,
            use_dual_spectrum=bool(mcfg.get("use_dual_spectrum", False)),
            visual_backbone=str(mcfg.get("visual_backbone", "custom_hr")),
            pretrained_visual=bool(mcfg.get("pretrained_visual", False)),
            visual_grid_size=int(mcfg.get("visual_grid_size", 8)),
            **common_kwargs,
        )
    if name == "dr_qgate_net":
        return DRQGateNet(
            sensor_channels=sensor_channels,
            window_samples=window_samples,
            image_channels=int(mcfg.get("image_channels", 3)),
            aux_image_channels=aux_image_channels,
            use_dual_spectrum=bool(mcfg.get("use_dual_spectrum", False)),
            visual_backbone=str(mcfg.get("visual_backbone", "custom_hr")),
            pretrained_visual=bool(mcfg.get("pretrained_visual", False)),
            visual_grid_size=int(mcfg.get("visual_grid_size", 8)),
            num_heads=int(mcfg.get("num_heads", 4)),
            num_bottlenecks=int(mcfg.get("num_bottlenecks", 4)),
            use_dual_scale=bool(mcfg.get("use_dual_scale", True)),
            use_orthogonal=bool(mcfg.get("use_orthogonal", True)),
            use_bottleneck_ca=bool(mcfg.get("use_bottleneck_ca", True)),
            use_uq_gate=bool(mcfg.get("use_uq_gate", True)),
            use_ema_debias=bool(mcfg.get("use_ema_debias", True)),
            use_aux_loss=bool(mcfg.get("use_aux_loss", True)),
            ema_momentum=float(mcfg.get("ema_momentum", 0.95)),
            gate_tau=float(mcfg.get("gate_tau", 1.0)),
            gate_gamma=float(mcfg.get("gate_gamma", 0.5)),
            **common_kwargs,
        )
    raise ValueError(
        f"Unsupported model name '{name}'. Expected one of: "
        "sensor_only, image_only, dr_qgate_net."
    )


def count_parameters(model: nn.Module) -> Dict[str, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": total, "trainable": trainable}
