"""Baseline models sharing the exact unified multimodal forward interface."""

from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn

from models.fusion import AttentionPool1D
from models.sensor_encoder import DualScaleModernConvEncoder
from models.visual_encoder import ExtensibleVisualEncoder


class SensorOnlyNet(nn.Module):
    """Unimodal inductive-probe baseline (ignores image branch)."""

    def __init__(
        self,
        sensor_channels: int = 3,
        embed_dim: int = 128,
        num_classes: int = 2,
        use_dual_scale: bool = True,
        dropout: float = 0.15,
        drop_path: float = 0.10,
    ) -> None:
        super().__init__()
        self.encoder = DualScaleModernConvEncoder(
            in_channels=sensor_channels,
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
    """Unimodal LWIR thermal image baseline (ignores sensor branch)."""

    def __init__(
        self,
        image_channels: int = 1,
        aux_image_channels: int = 3,
        use_dual_spectrum: bool = False,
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


class ConcatFusionNet(nn.Module):
    """Simple feature-concatenation + MLP multimodal fusion baseline."""

    def __init__(
        self,
        sensor_channels: int = 3,
        image_channels: int = 1,
        aux_image_channels: int = 3,
        use_dual_spectrum: bool = False,
        embed_dim: int = 128,
        num_classes: int = 2,
        use_dual_scale: bool = True,
        dropout: float = 0.15,
        drop_path: float = 0.10,
    ) -> None:
        super().__init__()
        self.sensor_encoder = DualScaleModernConvEncoder(
            in_channels=sensor_channels,
            embed_dim=embed_dim,
            use_dual_scale=use_dual_scale,
            dropout=dropout,
            drop_path=drop_path,
        )
        self.visual_encoder = ExtensibleVisualEncoder(
            image_channels=image_channels,
            aux_image_channels=aux_image_channels,
            embed_dim=embed_dim,
            use_dual_spectrum=use_dual_spectrum,
            dropout=dropout,
            drop_path=drop_path,
        )
        self.pool_s = AttentionPool1D(embed_dim)
        self.pool_v = AttentionPool1D(embed_dim)
        self.head = nn.Sequential(
            nn.LayerNorm(embed_dim * 2),
            nn.Linear(embed_dim * 2, embed_dim),
            nn.GELU(),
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
        bsz = sensor.shape[0]
        if modality_mask is None:
            modality_mask = torch.ones((bsz, 2), device=sensor.device, dtype=sensor.dtype)
        u_s = self.pool_s(self.sensor_encoder(sensor)) * modality_mask[:, 0:1]
        u_v = self.pool_v(self.visual_encoder(image, aux_image=aux_image, aux_mask=aux_mask)) * modality_mask[:, 1:2]
        logits = self.head(torch.cat([u_s, u_v], dim=-1))
        denom = modality_mask.sum(dim=-1, keepdim=True).clamp(min=1e-6)
        weights = modality_mask / denom
        return {
            "logits": logits,
            "modality_weights": weights,
            "aux_logits": {},
        }
