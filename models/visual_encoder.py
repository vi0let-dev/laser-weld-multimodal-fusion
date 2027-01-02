"""Clean-Room extensible visual encoder supporting 32x32 legacy and >=1K high-res images.

Supports four visual backbone modes via ``visual_backbone``:
- ``"custom_hr"`` (default): 4x early downsampling stem + 4-stage ``InvertedResidualSE``
  backbone (32x total stride) + ONNX-safe multi-scale pooling fusion -> ``8x8`` tokens.
  Suitable for 512x512, 1024x1024, or higher-resolution self-collected imagery.
- ``"custom_32"``: legacy stride-1 stem (8x total stride) tailored for 32x32 LWIR frames.
- ``"mobilenetv3_large"``: optional lightweight ``timm`` pretrained backbone
  (``mobilenetv3_large_100``), lazy-imported only when selected.
- ``"convnext_atto"``: optional lightweight ``timm`` pretrained backbone
  (``convnext_atto.d2_in1k``), lazy-imported only when selected.

All modes preserve the pluggable dual-spectrum extension interface via ``aux_stem`` +
``SpectralCrossGate`` and output ``(B, grid_size^2, embed_dim)`` tokens.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.sensor_encoder import DropPath

_TIMM_BACKBONE_MAP = {
    "mobilenetv3_large": "mobilenetv3_large_100",
    "convnext_atto": "convnext_atto.d2_in1k",
}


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
    """Mid-level channel + spatial gate fusing primary and auxiliary spectrum features.

    Respects ``aux_mask`` statically via elementwise multiplication so missing auxiliary
    spectrum smoothly degrades to the primary representation without control flow.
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
    """Visual token encoder mapping ``(B, C, H, W) -> (B, grid_size^2, embed_dim)``."""

    def __init__(
        self,
        image_channels: int = 1,
        aux_image_channels: int = 3,
        embed_dim: int = 128,
        use_dual_spectrum: bool = False,
        grid_size: int = 8,
        dropout: float = 0.15,
        drop_path: float = 0.10,
        visual_backbone: str = "custom_hr",
        pretrained_visual: bool = False,
    ) -> None:
        super().__init__()
        self.image_channels = int(image_channels)
        self.aux_image_channels = int(aux_image_channels)
        self.embed_dim = int(embed_dim)
        self.use_dual_spectrum = bool(use_dual_spectrum)
        self.grid_size = int(grid_size)
        self.num_tokens = self.grid_size * self.grid_size
        self.visual_backbone = str(visual_backbone).strip().lower()
        self.pretrained_visual = bool(pretrained_visual)

        self.pool = nn.AdaptiveAvgPool2d((self.grid_size, self.grid_size))
        self.aux_stem: Optional[nn.Module] = None
        self.spectral_gate: Optional[SpectralCrossGate] = None
        self.timm_backbone: Optional[nn.Module] = None

        if self.visual_backbone == "custom_hr":
            # 4x early downsampling stem for >=512 / >=1K images
            stem_ch = 32
            self.primary_stem = nn.Sequential(
                nn.Conv2d(image_channels, stem_ch, kernel_size=3, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(stem_ch),
                nn.SiLU(inplace=True),
                nn.Conv2d(stem_ch, stem_ch, kernel_size=3, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(stem_ch),
                nn.SiLU(inplace=True),
            )
            if self.use_dual_spectrum:
                self.aux_stem = nn.Sequential(
                    nn.Conv2d(
                        aux_image_channels, stem_ch, kernel_size=3, stride=2, padding=1, bias=False
                    ),
                    nn.BatchNorm2d(stem_ch),
                    nn.SiLU(inplace=True),
                    nn.Conv2d(stem_ch, stem_ch, kernel_size=3, stride=2, padding=1, bias=False),
                    nn.BatchNorm2d(stem_ch),
                    nn.SiLU(inplace=True),
                )
                self.spectral_gate = SpectralCrossGate(stem_ch)

            # 4x -> 8x -> 16x (c3) -> 32x (c5)
            self.stage_mid = nn.Sequential(
                InvertedResidualSEBlock(
                    stem_ch, 48, stride=2, expand_ratio=2, drop_path=drop_path * 0.25
                ),
                InvertedResidualSEBlock(
                    48, 96, stride=2, expand_ratio=2, drop_path=drop_path * 0.50
                ),
                InvertedResidualSEBlock(
                    96, 96, stride=1, expand_ratio=2, drop_path=drop_path * 0.50
                ),
            )
            self.stage_high = nn.Sequential(
                InvertedResidualSEBlock(
                    96, 128, stride=2, expand_ratio=2, drop_path=drop_path * 0.75
                ),
                InvertedResidualSEBlock(
                    128, 128, stride=1, expand_ratio=2, drop_path=drop_path * 0.75
                ),
                InvertedResidualSEBlock(
                    128, 160, stride=1, expand_ratio=2, drop_path=drop_path
                ),
            )
            self.lat_mid = nn.Sequential(
                nn.Conv2d(96, 128, kernel_size=1, bias=False),
                nn.BatchNorm2d(128),
            )
            self.lat_high = nn.Sequential(
                nn.Conv2d(160, 128, kernel_size=1, bias=False),
                nn.BatchNorm2d(128),
            )

        elif self.visual_backbone == "custom_32":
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

            self.backbone = nn.Sequential(
                InvertedResidualSEBlock(
                    stem_ch, 48, stride=2, expand_ratio=2, drop_path=drop_path * 0.3
                ),
                InvertedResidualSEBlock(
                    48, 96, stride=2, expand_ratio=2, drop_path=drop_path * 0.6
                ),
                InvertedResidualSEBlock(
                    96, 96, stride=1, expand_ratio=2, drop_path=drop_path * 0.6
                ),
                InvertedResidualSEBlock(
                    96, 128, stride=2, expand_ratio=2, drop_path=drop_path
                ),
                InvertedResidualSEBlock(
                    128, 128, stride=1, expand_ratio=2, drop_path=drop_path
                ),
            )

        elif self.visual_backbone in _TIMM_BACKBONE_MAP:
            try:
                import timm  # lazy import so default Clean-Room mode has zero timm dependency
            except ImportError as exc:
                raise ImportError(
                    f"visual_backbone='{self.visual_backbone}' requires 'timm'. "
                    "Please install it in your environment (e.g. pip install timm)."
                ) from exc

            model_id = _TIMM_BACKBONE_MAP[self.visual_backbone]
            self.timm_backbone = timm.create_model(
                model_id,
                pretrained=self.pretrained_visual,
                features_only=True,
                in_chans=image_channels,
                drop_path_rate=drop_path,
            )
            chs = self.timm_backbone.feature_info.channels()
            mid_ch, high_ch = int(chs[-2]), int(chs[-1])
            self.lat_mid = nn.Sequential(
                nn.Conv2d(mid_ch, 128, kernel_size=1, bias=False),
                nn.BatchNorm2d(128),
            )
            self.lat_high = nn.Sequential(
                nn.Conv2d(high_ch, 128, kernel_size=1, bias=False),
                nn.BatchNorm2d(128),
            )
            if self.use_dual_spectrum:
                # Fuse auxiliary spectrum at the pooled multi-scale feature level
                self.aux_stem = nn.Sequential(
                    nn.Conv2d(
                        aux_image_channels, 64, kernel_size=3, stride=2, padding=1, bias=False
                    ),
                    nn.BatchNorm2d(64),
                    nn.SiLU(inplace=True),
                    nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1, bias=False),
                    nn.BatchNorm2d(128),
                    nn.SiLU(inplace=True),
                )
                self.spectral_gate = SpectralCrossGate(128)
        else:
            supported = ["custom_hr", "custom_32", *sorted(_TIMM_BACKBONE_MAP.keys())]
            raise ValueError(
                f"Unsupported visual_backbone='{self.visual_backbone}'. Expected one of: {supported}"
            )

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
        """Encode image (or primary+auxiliary pair) into ``(B, grid_size^2, embed_dim)`` tokens."""
        if self.visual_backbone == "custom_hr":
            feat = self.primary_stem(image)
            if self.use_dual_spectrum and self.aux_stem is not None and aux_image is not None:
                feat_aux = self.aux_stem(aux_image)
                if feat_aux.shape[-2:] != feat.shape[-2:]:
                    feat_aux = F.interpolate(
                        feat_aux, size=feat.shape[-2:], mode="bilinear", align_corners=False
                    )
                feat = self.spectral_gate(feat, feat_aux, aux_mask=aux_mask)
            c3 = self.stage_mid(feat)
            c5 = self.stage_high(c3)
            p_mid = self.pool(self.lat_mid(c3))
            p_high = self.pool(self.lat_high(c5))
            feat = F.silu(p_mid + p_high)

        elif self.visual_backbone == "custom_32":
            feat = self.primary_stem(image)
            if self.use_dual_spectrum and self.aux_stem is not None and aux_image is not None:
                feat_aux = self.aux_stem(aux_image)
                feat = self.spectral_gate(feat, feat_aux, aux_mask=aux_mask)
            feat = self.pool(self.backbone(feat))

        else:  # timm backbone
            assert self.timm_backbone is not None
            feats = self.timm_backbone(image)
            p_mid = self.pool(self.lat_mid(feats[-2]))
            p_high = self.pool(self.lat_high(feats[-1]))
            feat = F.silu(p_mid + p_high)
            if self.use_dual_spectrum and self.aux_stem is not None and aux_image is not None:
                feat_aux = self.pool(self.aux_stem(aux_image))
                feat = self.spectral_gate(feat, feat_aux, aux_mask=aux_mask)

        tokens = feat.flatten(2).transpose(1, 2)  # (B, grid_size^2, 128)
        tokens = self.out_norm(self.proj(tokens) + self.pos_emb)
        return tokens
