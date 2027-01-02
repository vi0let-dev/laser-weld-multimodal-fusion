"""Unimodal baseline models sharing the unified multimodal forward interface."""

from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn

from models.fusion import AttentionPool1D
from models.sensor_encoder import DualScaleModernConvEncoder
from models.visual_encoder import ExtensibleVisualEncoder


class SensorOnlyNet(nn.Module):
    """Unimodal time-series sensor baseline (ignores image branch)."""

    def __init__(
        self,
        sensor_channels: int = 12,
        window_samples: int = 64,
        embed_dim: int = 128,
        num_classes: int = 2,
        use_dual_scale: bool = True,
        dropout: float = 0.15,
        drop_path: float = 0.10,
    ) -> None:
        super().__init__()
        self.encoder = DualScaleModernConvEncoder(
            in_channels=sensor_channels,
            window_samples=window_samples,
            embed_dim=embed_dim,
            use_dual_scale=use_dual_scale,
            dropout=dropout,
            drop_path=drop_path,
        )
        self.pool = AttentionPool1D(embed_dim)
        self.head = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Dropout(dropout),
            nn.Linear(embed_dim, num_classes),
        )

    def forward(
        self,
        sensor: torch.Tensor,
        image: torch.Tensor,
        modality_mask: Optional[torch.Tensor] = None,
        aux_image: Optional[torch.Tensor] = None,
        aux_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, object]:
        del image, aux_image, aux_mask
        h_s = self.encoder(sensor)
        u_s = self.pool(h_s)
        logits = self.head(u_s)
        weights = torch.tensor([1.0, 0.0], device=sensor.device, dtype=sensor.dtype).expand(
            sensor.shape[0], -1
        )
        return {
            "logits": logits,
            "modality_weights": weights,
            "aux_logits": {},
        }


class ImageOnlyNet(nn.Module):
    """Unimodal high-resolution RGB image baseline (ignores sensor branch)."""

    def __init__(
        self,
        image_channels: int = 3,
        aux_image_channels: int = 3,
        use_dual_spectrum: bool = False,
        visual_backbone: str = "custom_hr",
        pretrained_visual: bool = False,
        visual_grid_size: int = 8,
        embed_dim: int = 128,
        num_classes: int = 2,
        dropout: float = 0.15,
        drop_path: float = 0.10,
    ) -> None:
        super().__init__()
        self.encoder = ExtensibleVisualEncoder(
            image_channels=image_channels,
            aux_image_channels=aux_image_channels,
            embed_dim=embed_dim,
            use_dual_spectrum=use_dual_spectrum,
            grid_size=visual_grid_size,
            dropout=dropout,
            drop_path=drop_path,
            visual_backbone=visual_backbone,
            pretrained_visual=pretrained_visual,
        )
        self.pool = AttentionPool1D(embed_dim)
        self.head = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Dropout(dropout),
            nn.Linear(embed_dim, num_classes),
        )

    def forward(
        self,
        sensor: torch.Tensor,
        image: torch.Tensor,
        modality_mask: Optional[torch.Tensor] = None,
        aux_image: Optional[torch.Tensor] = None,
        aux_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, object]:
        del sensor
        h_v = self.encoder(image, aux_image=aux_image, aux_mask=aux_mask)
        u_v = self.pool(h_v)
        logits = self.head(u_v)
        weights = torch.tensor([0.0, 1.0], device=image.device, dtype=image.dtype).expand(
            image.shape[0], -1
        )
        return {
            "logits": logits,
            "modality_weights": weights,
            "aux_logits": {},
        }
