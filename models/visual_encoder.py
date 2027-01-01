"""Clean-Room lightweight extensible visual encoder (single IR / pluggable RGB+IR).

Designed for 32x32 LWIR thermal frames with zero aggressive early downsampling
and an explicit pluggable dual-spectrum extension interface via ``aux_stem`` +
mid-level ``SpectralCrossGate``.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn

from models.sensor_encoder import DropPath


class SEBlock2D(nn.Module):
    """Lightweight Squeeze-and-Excitation channel attention."""

    def __init__(self, channels: int, reduction: int = 4) -> None:
        super().__init__()
        mid = max(channels // reduction, 8)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(channels, mid, kernel_size=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(mid, channels, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.fc(self.pool(x))


class InvertedResidualSEBlock(nn.Module):
    """Lightweight MobileNetV3-style inverted residual block with SE gating."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        stride: int = 1,
        expand_ratio: int = 2,
        drop_path: float = 0.0,
    ) -> None:
        super().__init__()
        mid_ch = in_ch * expand_ratio
        self.use_residual = stride == 1 and in_ch == out_ch
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, mid_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(mid_ch),
            nn.SiLU(inplace=True),
            nn.Conv2d(
                mid_ch, mid_ch, kernel_size=3, stride=stride, padding=1, groups=mid_ch, bias=False
            ),
            nn.BatchNorm2d(mid_ch),
            nn.SiLU(inplace=True),
            SEBlock2D(mid_ch),
            nn.Conv2d(mid_ch, out_ch, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_ch),
        )
        self.drop_path = DropPath(drop_path)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.block(x)
        if self.use_residual:
            return x + self.drop_path(out)
        return out


class SpectralCrossGate(nn.Module):
    """Mid-level channel + spatial gate fusing primary (IR) and auxiliary (RGB) stems.

    Respects ``aux_mask`` statically via elementwise multiplication so missing RGB
    smoothly degrades to the single-spectrum IR representation without control flow.
    """

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.channel_gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels * 2, channels, kernel_size=1),
            nn.SiLU(inplace=True),
            nn.Conv2d(channels, channels, kernel_size=1),
            nn.Sigmoid(),
        )
        self.spatial_gate = nn.Sequential(
            nn.Conv2d(channels * 2, 1, kernel_size=3, padding=1),
            nn.Sigmoid(),
        )

    def forward(
        self,
        f_primary: torch.Tensor,
        f_aux: torch.Tensor,
        aux_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        cat = torch.cat([f_primary, f_aux], dim=1)
        gate = self.channel_gate(cat) * self.spatial_gate(cat)
        if aux_mask is not None:
            m = aux_mask.view(-1, 1, 1, 1).to(f_primary.dtype)
            return f_primary + m * gate * f_aux
        return f_primary + gate * f_aux


class ExtensibleVisualEncoder(nn.Module):
    """Visual token encoder mapping ``(B, C1, 32, 32) -> (B, 16, D)``.

    When ``use_dual_spectrum=True``, instantiates an independent shallow ``aux_stem``
    (e.g. for 3-channel RGB) and ``SpectralCrossGate`` before the shared backbone,
    keeping parameter growth minimal and supporting missing auxiliary spectrum.
    """

    def __init__(
        self,
        image_channels: int = 1,
        aux_image_channels: int = 3,
        embed_dim: int = 128,
        use_dual_spectrum: bool = False,
        grid_size: int = 4,
        dropout: float = 0.15,
        drop_path: float = 0.10,
    ) -> None:
        super().__init__()
        self.image_channels = int(image_channels)
        self.aux_image_channels = int(aux_image_channels)
        self.embed_dim = int(embed_dim)
        self.use_dual_spectrum = bool(use_dual_spectrum)
        self.grid_size = int(grid_size)
        self.num_tokens = self.grid_size * self.grid_size

        stem_ch = 32
        self.primary_stem = nn.Sequential(
            nn.Conv2d(image_channels, stem_ch, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(stem_ch),
            nn.SiLU(inplace=True),
        )

        if self.use_dual_spectrum:
            self.aux_stem = nn.Sequential(
                nn.Conv2d(
                    aux_image_channels, stem_ch, kernel_size=3, stride=1, padding=1, bias=False
                ),
                nn.BatchNorm2d(stem_ch),
                nn.SiLU(inplace=True),
            )
            self.spectral_gate = SpectralCrossGate(stem_ch)
        else:
            self.aux_stem = None
            self.spectral_gate = None

        # Shared 3-stage lightweight backbone: 32x32 -> 16x16 -> 8x8 -> 4x4
        self.backbone = nn.Sequential(
            InvertedResidualSEBlock(stem_ch, 48, stride=2, expand_ratio=2, drop_path=drop_path * 0.3),
            InvertedResidualSEBlock(48, 96, stride=2, expand_ratio=2, drop_path=drop_path * 0.6),
            InvertedResidualSEBlock(96, 96, stride=1, expand_ratio=2, drop_path=drop_path * 0.6),
            InvertedResidualSEBlock(96, 128, stride=2, expand_ratio=2, drop_path=drop_path),
            InvertedResidualSEBlock(128, 128, stride=1, expand_ratio=2, drop_path=drop_path),
        )
        self.pool = nn.AdaptiveAvgPool2d((self.grid_size, self.grid_size))
        self.proj = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(128, embed_dim),
        )
        self.pos_emb = nn.Parameter(torch.zeros(1, self.num_tokens, embed_dim))
        nn.init.trunc_normal_(self.pos_emb, std=0.02)
        self.out_norm = nn.LayerNorm(embed_dim)

    def forward(
        self,
        image: torch.Tensor,
        aux_image: Optional[torch.Tensor] = None,
        aux_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Encode single IR frame (or optional IR+RGB pair) into ``(B, 16, D)`` tokens."""
        feat = self.primary_stem(image)
        if self.use_dual_spectrum and self.aux_stem is not None and aux_image is not None:
            feat_aux = self.aux_stem(aux_image)
            feat = self.spectral_gate(feat, feat_aux, aux_mask=aux_mask)

        feat = self.backbone(feat)
        feat = self.pool(feat)  # (B, 128, 4, 4)
        tokens = feat.flatten(2).transpose(1, 2)  # (B, 16, 128)
        tokens = self.out_norm(self.proj(tokens) + self.pos_emb)
        return tokens
