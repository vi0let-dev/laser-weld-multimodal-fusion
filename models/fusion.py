"""Clean-Room cross-modal fusion modules: DLB-CA and Unbiased Quality Gate (UQ-Gate).

All attention and masking operators use explicit matrix multiplications and
additive float masks so static-graph ONNX Opset-17 export works cleanly.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn


class CleanRoomMHA(nn.Module):
    """Explicit pure-matmul Multi-Head Attention with additive float mask."""

    def __init__(self, embed_dim: int = 128, num_heads: int = 4, dropout: float = 0.15) -> None:
        super().__init__()
        if embed_dim % num_heads != 0:
            raise ValueError(f"embed_dim ({embed_dim}) must be divisible by num_heads ({num_heads})")
        self.embed_dim = int(embed_dim)
        self.num_heads = int(num_heads)
        self.head_dim = embed_dim // num_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)

        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        self.attn_drop = nn.Dropout(dropout)
        self.proj_drop = nn.Dropout(dropout)

    def forward(
        self,
        query: torch.Tensor,
        key_value: torch.Tensor,
        key_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute MHA with shapes ``query: (B, N_q, D)``, ``key_value: (B, N_k, D)``.

        ``key_mask`` uses ``1.0`` for valid tokens and ``0.0`` for masked tokens.
        """
        bsz, n_q, _ = query.shape
        n_k = key_value.shape[1]

        q = self.q_proj(query).view(bsz, n_q, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(key_value).view(bsz, n_k, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(key_value).view(bsz, n_k, self.num_heads, self.head_dim).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale  # (B, H, N_q, N_k)
        if key_mask is not None:
            # Additive float mask avoids boolean-mask / Inf quirks in ONNX export
            add_mask = (1.0 - key_mask.to(scores.dtype)) * (-1.0e4)
            scores = scores + add_mask.unsqueeze(1).unsqueeze(2)

        attn = torch.softmax(scores, dim=-1)
        attn = self.attn_drop(attn)
        out = torch.matmul(attn, v)  # (B, H, N_q, head_dim)
        out = out.transpose(1, 2).contiguous().view(bsz, n_q, self.embed_dim)
        return self.proj_drop(self.out_proj(out))


class AttentionPool1D(nn.Module):
    """Learnable weighted token pooling ``(B, N, D) -> (B, D)``."""

    def __init__(self, embed_dim: int) -> None:
        super().__init__()
        self.score = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, embed_dim // 2),
            nn.Tanh(),
            nn.Linear(embed_dim // 2, 1),
        )

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        weights = torch.softmax(self.score(tokens), dim=1)  # (B, N, 1)
        return (weights * tokens).sum(dim=1)


def frobenius_orthogonal_decompose(
    h: torch.Tensor,
    proj_shared: nn.Module,
    eps: float = 1e-6,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Analytically split ``h`` into shared ``S`` and private ``P`` with ``<P, S>_F = 0``."""
    shared = proj_shared(h)
    inner = (h * shared).sum(dim=(1, 2), keepdim=True)
    norm_sq = (shared * shared).sum(dim=(1, 2), keepdim=True) + eps
    private = h - (inner / norm_sq) * shared
    return shared, private


class DLBCrossAttention(nn.Module):
    """Disentangled Latent-Bottleneck Cross-Attention (Innovation 1).

    1. Decomposes each modality token sequence into strictly Frobenius-orthogonal
       shared/private subspaces (``<P_m, S_m>_F = 0``).
    2. Exchanges cross-modal shared information through ``M`` learnable bottleneck
       anchors via linear-complexity Gather-Scatter MHA (``O((N_s + N_v) * M * D)``).
    3. Re-injects gated private residuals and pools to fixed vectors ``(u_s, u_v)``.
    """

    def __init__(
        self,
        embed_dim: int = 128,
        num_heads: int = 4,
        num_bottlenecks: int = 4,
        dropout: float = 0.15,
        use_orthogonal: bool = True,
        use_bottleneck_ca: bool = True,
    ) -> None:
        super().__init__()
        self.embed_dim = int(embed_dim)
        self.num_bottlenecks = int(num_bottlenecks)
        self.use_orthogonal = bool(use_orthogonal)
        self.use_bottleneck_ca = bool(use_bottleneck_ca)

        if self.use_orthogonal:
            self.sh_proj_s = nn.Linear(embed_dim, embed_dim)
            self.sh_proj_v = nn.Linear(embed_dim, embed_dim)
            self.priv_gate_s = nn.Parameter(torch.zeros(1))
            self.priv_gate_v = nn.Parameter(torch.zeros(1))

        if self.use_bottleneck_ca:
            self.bottleneck_tokens = nn.Parameter(
                torch.randn(1, num_bottlenecks, embed_dim) * 0.02
            )
            self.gather_mha = CleanRoomMHA(embed_dim, num_heads, dropout)
            self.scatter_mha_s = CleanRoomMHA(embed_dim, num_heads, dropout)
            self.scatter_mha_v = CleanRoomMHA(embed_dim, num_heads, dropout)
            self.norm_bot = nn.LayerNorm(embed_dim)
            self.norm_s = nn.LayerNorm(embed_dim)
            self.norm_v = nn.LayerNorm(embed_dim)

        self.pool_s = AttentionPool1D(embed_dim)
        self.pool_v = AttentionPool1D(embed_dim)

    def forward(
        self,
        h_s: torch.Tensor,
        h_v: torch.Tensor,
        modality_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        """Return ``(u_s, u_v, debug_dict)``."""
        bsz, n_s, _ = h_s.shape
        n_v = h_v.shape[1]

        debug: Dict[str, torch.Tensor] = {}
        if self.use_orthogonal:
            s_s, p_s = frobenius_orthogonal_decompose(h_s, self.sh_proj_s)
            s_v, p_v = frobenius_orthogonal_decompose(h_v, self.sh_proj_v)
            debug["s_s"] = s_s
            debug["p_s"] = p_s
            debug["s_v"] = s_v
            debug["p_v"] = p_v
        else:
            s_s, p_s = h_s, None
            s_v, p_v = h_v, None

        if self.use_bottleneck_ca:
            z_bot = self.bottleneck_tokens.expand(bsz, -1, -1)
            s_cat = torch.cat([s_s, s_v], dim=1)
            mask_s = modality_mask[:, 0:1].expand(bsz, n_s)
            mask_v = modality_mask[:, 1:2].expand(bsz, n_v)
            kv_mask = torch.cat([mask_s, mask_v], dim=1)

            z_bot = self.norm_bot(z_bot + self.gather_mha(z_bot, s_cat, key_mask=kv_mask))
            s_s_out = self.norm_s(s_s + self.scatter_mha_s(s_s, z_bot))
            s_v_out = self.norm_v(s_v + self.scatter_mha_v(s_v, z_bot))
            debug["z_bot"] = z_bot
        else:
            s_s_out = s_s
            s_v_out = s_v

        if self.use_orthogonal and p_s is not None and p_v is not None:
            out_s = s_s_out + torch.sigmoid(self.priv_gate_s) * p_s
            out_v = s_v_out + torch.sigmoid(self.priv_gate_v) * p_v
        else:
            out_s = s_s_out
            out_v = s_v_out

        u_s = self.pool_s(out_s)
        u_v = self.pool_v(out_v)
        return u_s, u_v, debug


class UnbiasedQualityGate(nn.Module):
    """Quality-calibrated fusion gate with missing prototypes & EMA debiasing (Innovation 2).

    At inference and ONNX export, ``ema_alpha`` is frozen as a static buffer, yielding
    single-pass noise-adaptive weighting with zero extra forward passes.
    """

    def __init__(
        self,
        embed_dim: int = 128,
        num_modalities: int = 2,
        use_uq_gate: bool = True,
        use_ema_debias: bool = True,
        ema_momentum: float = 0.95,
        tau: float = 1.0,
        gamma: float = 0.5,
    ) -> None:
        super().__init__()
        self.embed_dim = int(embed_dim)
        self.num_modalities = int(num_modalities)
        self.use_uq_gate = bool(use_uq_gate)
        self.use_ema_debias = bool(use_ema_debias)
        self.ema_momentum = float(ema_momentum)
        self.tau = float(tau)
        self.gamma = float(gamma)

        self.e_miss = nn.Parameter(torch.randn(num_modalities, embed_dim) * 0.02)
        self.unc_mlp = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Linear(embed_dim, embed_dim // 2),
            nn.GELU(),
            nn.Linear(embed_dim // 2, 1),
        )
        # Static prior buffer updated during training via EMA, frozen at eval/ONNX
        self.register_buffer("ema_alpha", torch.ones(num_modalities, dtype=torch.float32))

    def fill_missing(
        self,
        u_list: List[torch.Tensor],
        modality_mask: torch.Tensor,
    ) -> List[torch.Tensor]:
        filled: List[torch.Tensor] = []
        for idx, u_m in enumerate(u_list):
            m = modality_mask[:, idx : idx + 1].to(u_m.dtype)
            proto = self.e_miss[idx : idx + 1].to(u_m.dtype)
            filled.append(m * u_m + (1.0 - m) * proto)
        return filled

    def predict_log_sigma2(self, u_m: torch.Tensor) -> torch.Tensor:
        return self.unc_mlp(u_m).squeeze(-1).clamp(-6.0, 6.0)

    def forward(
        self,
        u_list: List[torch.Tensor],
        modality_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, List[torch.Tensor]]:
        """Fuse ``u_list`` into ``(z_fused, weights, log_sigma2, u_filled)``."""
        u_filled = self.fill_missing(u_list, modality_mask)
        stacked = torch.stack(u_filled, dim=1)  # (B, M, D)
        log_sigma2 = torch.stack([self.predict_log_sigma2(u) for u in u_filled], dim=1)  # (B, M)

        mask_f = modality_mask.to(stacked.dtype)
        mask_bias = (1.0 - mask_f) * (-1.0e4)

        if self.use_uq_gate:
            score = -self.tau * log_sigma2 + mask_bias
            if self.use_ema_debias:
                alpha_prior = torch.log(self.ema_alpha.clamp(min=1e-4)).to(stacked.dtype)
                score = score - self.gamma * alpha_prior.unsqueeze(0)
        else:
            # Uniform masked weighting when UQ-Gate is ablated off
            score = mask_bias

        weights = torch.softmax(score, dim=-1)  # (B, M)
        z_fused = (weights.unsqueeze(-1) * stacked).sum(dim=1)  # (B, D)
        return z_fused, weights, log_sigma2, u_filled

    @torch.no_grad()
    def update_ema_alpha(
        self,
        fused_logits: torch.Tensor,
        aux_logits_list: List[torch.Tensor],
        modality_mask: torch.Tensor,
    ) -> None:
        """Update EMA modality dependency prior using fused-vs-unimodal L1 logit shift."""
        if not (self.use_uq_gate and self.use_ema_debias):
            return
        divs: List[torch.Tensor] = []
        for idx, aux_logits in enumerate(aux_logits_list):
            m = modality_mask[:, idx].to(fused_logits.dtype)
            denom = m.sum()
            if denom.item() < 1.0:
                divs.append(self.ema_alpha[idx].detach())
            else:
                l1 = (fused_logits - aux_logits).abs().mean(dim=-1)
                d_m = (l1 * m).sum() / denom
                divs.append(d_m.clamp(min=1e-4))
        d_vec = torch.stack(divs).to(self.ema_alpha.dtype)
        # Normalize mean dependency around 1.0 so prior remains scale-invariant
        d_norm = d_vec * (float(self.num_modalities) / (d_vec.sum() + 1e-6))
        d_norm = d_norm.clamp(min=0.1, max=5.0)
        self.ema_alpha.mul_(self.ema_momentum).add_(d_norm * (1.0 - self.ema_momentum))

    def compute_uncertainty_loss(
        self,
        u_filled: List[torch.Tensor],
        modality_mask: torch.Tensor,
        noise_std_range: Tuple[float, float] = (0.05, 0.50),
    ) -> torch.Tensor:
        """Calibrate uncertainty MLP using controlled Gaussian noise + stop-gradient."""
        lo, hi = float(noise_std_range[0]), float(noise_std_range[1])
        losses: List[torch.Tensor] = []
        for idx, u_m in enumerate(u_filled):
            # Stop gradient so noise calibration never corrupts encoder semantics
            u_det = u_m.detach()
            sigma = torch.empty(
                (u_det.shape[0], 1), device=u_det.device, dtype=u_det.dtype
            ).uniform_(lo, hi)
            noisy = u_det + torch.randn_like(u_det) * sigma
            pred_log_var = self.predict_log_sigma2(noisy)
            target_log_var = torch.log(sigma.squeeze(-1).pow(2) + 1e-6).clamp(-6.0, 6.0)
            m = modality_mask[:, idx].to(u_det.dtype)
            denom = m.sum().clamp(min=1.0)
            losses.append((((pred_log_var - target_log_var) ** 2) * m).sum() / denom)
        return sum(losses) / float(len(losses))
