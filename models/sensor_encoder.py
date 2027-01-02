"""Clean-Room dual-scale modern pure-convolution sensor time-series encoder.

Inspired architecturally by ModernTCN (large-kernel depthwise 1D convolution +
decoupled cross-feature/cross-channel ConvFFN), written completely from scratch
with standard ONNX Opset-17 friendly operators.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn


class DropPath(nn.Module):
    """Stochastic depth per sample (identity at evaluation time)."""

    def __init__(self, drop_prob: float = 0.0) -> None:
        super().__init__()
        self.drop_prob = float(drop_prob)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.drop_prob <= 0.0 or not self.training:
            return x
        keep_prob = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        mask = x.new_empty(shape).bernoulli_(keep_prob)
        return x * mask.div(keep_prob)


class ModernConv1DBlock(nn.Module):
    """Pure 1D convolution block with large-kernel DWConv and decoupled ConvFFN1/2."""

    def __init__(
        self,
        dim: int,
        kernel_size: int = 7,
        ffn_expansion: int = 2,
        dropout: float = 0.15,
        drop_path: float = 0.10,
    ) -> None:
        super().__init__()
        padding = kernel_size // 2
        self.dw_conv = nn.Conv1d(dim, dim, kernel_size=kernel_size, padding=padding, groups=dim)
        self.norm1 = nn.LayerNorm(dim)
        hidden = dim * ffn_expansion
        # ConvFFN1: cross-feature pointwise mixing per temporal token
        self.ffn1 = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, dim),
            nn.Dropout(dropout),
        )
        # ConvFFN2: local grouped spatio-channel coupling along time
        groups = 4 if dim % 4 == 0 else 1
        self.norm2 = nn.LayerNorm(dim)
        self.ffn2 = nn.Sequential(
            nn.Conv1d(dim, dim, kernel_size=3, padding=1, groups=groups),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(dim, dim, kernel_size=1),
            nn.Dropout(dropout),
        )
        self.drop_path = DropPath(drop_path)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Input/output shape: ``(B, D, N_t)``."""
        residual = x
        h = self.dw_conv(x)
        h_t = self.norm1(h.transpose(1, 2))
        h_t = self.ffn1(h_t)
        x = residual + self.drop_path(h_t.transpose(1, 2))

        h2 = self.norm2(x.transpose(1, 2)).transpose(1, 2)
        h2 = self.ffn2(h2)
        x = x + self.drop_path(h2)
        return x


class DualScaleModernConvEncoder(nn.Module):
    """Dual-scale 1D sensor encoder mapping ``(B, C, T) -> (B, num_tokens, D)``.

    - **Macro-Trend branch**: ``AvgPool1d(macro_pool_k)`` -> ``Patch Conv1d(k=macro_patch, s=macro_patch)`` ->
      2x ``ModernConv1DBlock``. Preserves low-frequency state/trend drift.
    - **Micro-Dynamic branch**: window-centered ``x - mean_t(x)`` ->
      ``Patch Conv1d(k=micro_patch, s=micro_patch)`` -> 2x ``ModernConv1DBlock``. Captures high-frequency
      oscillations and transient control/sensor fluctuations.
    - Also accepts an optional explicit ``sensor_hf`` tensor for future dual-rate
      (low-rate + high-rate) sensor datasets.
    """

    def __init__(
        self,
        in_channels: int = 12,
        window_samples: int = 64,
        embed_dim: int = 128,
        num_tokens: int = 16,
        use_dual_scale: bool = True,
        dropout: float = 0.15,
        drop_path: float = 0.10,
    ) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.window_samples = int(window_samples)
        self.embed_dim = int(embed_dim)
        self.num_tokens = int(num_tokens)
        self.use_dual_scale = bool(use_dual_scale)

        patch = max(1, self.window_samples // self.num_tokens)
        macro_pool_k = min(4, max(1, patch // 2)) if patch >= 2 else 1
        macro_patch = max(1, patch // macro_pool_k)
        micro_patch = patch

        if self.use_dual_scale:
            self.macro_pool = nn.AvgPool1d(kernel_size=macro_pool_k, stride=macro_pool_k)
            self.macro_stem = nn.Sequential(
                nn.Conv1d(in_channels, embed_dim, kernel_size=macro_patch, stride=macro_patch),
                nn.BatchNorm1d(embed_dim),
                nn.GELU(),
            )
            self.macro_blocks = nn.Sequential(
                ModernConv1DBlock(embed_dim, kernel_size=7, dropout=dropout, drop_path=drop_path * 0.5),
                ModernConv1DBlock(embed_dim, kernel_size=7, dropout=dropout, drop_path=drop_path),
            )

            self.micro_stem = nn.Sequential(
                nn.Conv1d(in_channels, embed_dim, kernel_size=micro_patch, stride=micro_patch),
                nn.BatchNorm1d(embed_dim),
                nn.GELU(),
            )
            self.micro_blocks = nn.Sequential(
                ModernConv1DBlock(embed_dim, kernel_size=7, dropout=dropout, drop_path=drop_path * 0.5),
                ModernConv1DBlock(embed_dim, kernel_size=7, dropout=dropout, drop_path=drop_path),
            )

            self.scale_gate = nn.Sequential(
                nn.Linear(embed_dim * 2, embed_dim),
                nn.Sigmoid(),
            )
        else:
            self.single_stem = nn.Sequential(
                nn.Conv1d(in_channels, embed_dim, kernel_size=micro_patch, stride=micro_patch),
                nn.BatchNorm1d(embed_dim),
                nn.GELU(),
            )
            self.single_blocks = nn.Sequential(
                ModernConv1DBlock(embed_dim, kernel_size=7, dropout=dropout, drop_path=drop_path * 0.5),
                ModernConv1DBlock(embed_dim, kernel_size=7, dropout=dropout, drop_path=drop_path),
            )

        self.pos_emb = nn.Parameter(torch.zeros(1, num_tokens, embed_dim))
        nn.init.trunc_normal_(self.pos_emb, std=0.02)
        self.out_norm = nn.LayerNorm(embed_dim)

    def forward(
        self,
        sensor: torch.Tensor,
        sensor_hf: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Encode sensor window ``(B, C, T)`` into token sequence ``(B, num_tokens, D)``."""
        if self.use_dual_scale:
            x_macro = self.macro_pool(sensor)
            h_macro = self.macro_blocks(self.macro_stem(x_macro))  # (B, D, N_t)

            hf_in = sensor if sensor_hf is None else sensor_hf
            x_micro = hf_in - hf_in.mean(dim=-1, keepdim=True)
            h_micro = self.micro_blocks(self.micro_stem(x_micro))  # (B, D, N_t)

            if h_macro.shape[-1] != self.num_tokens:
                h_macro = nn.functional.adaptive_avg_pool1d(h_macro, self.num_tokens)
            if h_micro.shape[-1] != self.num_tokens:
                h_micro = nn.functional.adaptive_avg_pool1d(h_micro, self.num_tokens)

            t_macro = h_macro.transpose(1, 2)  # (B, N_t, D)
            t_micro = h_micro.transpose(1, 2)
            gate = self.scale_gate(torch.cat([t_macro, t_micro], dim=-1))
            tokens = gate * t_macro + (1.0 - gate) * t_micro
        else:
            h = self.single_blocks(self.single_stem(sensor))
            if h.shape[-1] != self.num_tokens:
                h = nn.functional.adaptive_avg_pool1d(h, self.num_tokens)
            tokens = h.transpose(1, 2)

        tokens = self.out_norm(tokens + self.pos_emb)
        return tokens
