"""DR-QGateNet: Dual-Scale Disentangled & Quality-Calibrated Bottleneck Fusion Network."""

from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.fusion import DLBCrossAttention, UnbiasedQualityGate
from models.sensor_encoder import DualScaleModernConvEncoder
from models.visual_encoder import ExtensibleVisualEncoder


class DRQGateNet(nn.Module):
    """Original Clean-Room multimodal network combining DLB-CA and UQ-Gate."""

    def __init__(
        self,
        sensor_channels: int = 12,
        window_samples: int = 64,
        image_channels: int = 3,
        aux_image_channels: int = 3,
        use_dual_spectrum: bool = False,
        visual_backbone: str = "custom_hr",
        pretrained_visual: bool = False,
        visual_grid_size: int = 8,
        embed_dim: int = 128,
        num_classes: int = 2,
        num_heads: int = 4,
        num_bottlenecks: int = 4,
        dropout: float = 0.15,
        drop_path: float = 0.10,
        use_dual_scale: bool = True,
        use_orthogonal: bool = True,
        use_bottleneck_ca: bool = True,
        use_uq_gate: bool = True,
        use_ema_debias: bool = True,
        use_aux_loss: bool = True,
        ema_momentum: float = 0.95,
        gate_tau: float = 1.0,
        gate_gamma: float = 0.5,
    ) -> None:
        super().__init__()
        self.use_aux_loss = bool(use_aux_loss)
        self.use_uq_gate = bool(use_uq_gate)

        self.sensor_encoder = DualScaleModernConvEncoder(
            in_channels=sensor_channels,
            window_samples=window_samples,
            embed_dim=embed_dim,
            num_tokens=16,
            use_dual_scale=use_dual_scale,
            dropout=dropout,
            drop_path=drop_path,
        )
        self.visual_encoder = ExtensibleVisualEncoder(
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
        self.fusion_ca = DLBCrossAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            num_bottlenecks=num_bottlenecks,
            dropout=dropout,
            use_orthogonal=use_orthogonal,
            use_bottleneck_ca=use_bottleneck_ca,
        )
        self.uq_gate = UnbiasedQualityGate(
            embed_dim=embed_dim,
            num_modalities=2,
            use_uq_gate=use_uq_gate,
            use_ema_debias=use_ema_debias,
            ema_momentum=ema_momentum,
            tau=gate_tau,
            gamma=gate_gamma,
        )
        self.head_fused = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Dropout(dropout),
            nn.Linear(embed_dim, num_classes),
        )
        self.head_sensor = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Dropout(dropout),
            nn.Linear(embed_dim, num_classes),
        )
        self.head_visual = nn.Sequential(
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
        return_debug: bool = False,
    ) -> Dict[str, object]:
        bsz = sensor.shape[0]
        if modality_mask is None:
            modality_mask = torch.ones((bsz, 2), device=sensor.device, dtype=sensor.dtype)

        h_s = self.sensor_encoder(sensor)
        h_v = self.visual_encoder(image, aux_image=aux_image, aux_mask=aux_mask)
        u_s, u_v, ca_debug = self.fusion_ca(h_s, h_v, modality_mask=modality_mask)

        z_fused, weights, log_sigma2, u_filled = self.uq_gate(
            [u_s, u_v], modality_mask=modality_mask
        )

        logits = self.head_fused(z_fused)
        aux_logits = {
            "sensor": self.head_sensor(u_filled[0]),
            "visual": self.head_visual(u_filled[1]),
        }

        out: Dict[str, object] = {
            "logits": logits,
            "modality_weights": weights,
            "log_sigma2": log_sigma2,
            "aux_logits": aux_logits,
            "u_filled": u_filled,
        }
        if return_debug:
            out["debug"] = ca_debug
        return out


class MultimodalLoss(nn.Module):
    """Joint classification + unimodal auxiliary + stop-gradient noise calibration loss."""

    def __init__(
        self,
        label_smoothing: float = 0.05,
        aux_loss_weight: float = 0.30,
        unc_loss_weight: float = 0.15,
        unc_noise_std_range: Tuple[float, float] = (0.05, 0.50),
        use_aux_loss: bool = True,
        use_uq_loss: bool = True,
        class_weights: Optional[Sequence[float]] = None,
    ) -> None:
        super().__init__()
        self.label_smoothing = float(label_smoothing)
        self.aux_loss_weight = float(aux_loss_weight)
        self.unc_loss_weight = float(unc_loss_weight)
        self.unc_noise_std_range = tuple(unc_noise_std_range)
        self.use_aux_loss = bool(use_aux_loss)
        self.use_uq_loss = bool(use_uq_loss)
        if class_weights is not None:
            cw = torch.tensor(list(class_weights), dtype=torch.float32)
        else:
            cw = None
        self.register_buffer("class_weights", cw)

    def forward(
        self,
        model: nn.Module,
        outputs: Dict[str, object],
        targets: torch.Tensor,
        modality_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        logits = outputs["logits"]
        assert isinstance(logits, torch.Tensor)
        w = (
            self.class_weights.to(device=logits.device, dtype=logits.dtype)
            if self.class_weights is not None
            else None
        )
        loss_task = F.cross_entropy(
            logits, targets, weight=w, label_smoothing=self.label_smoothing
        )
        total = loss_task
        stats: Dict[str, float] = {"loss_task": float(loss_task.detach().item())}

        aux_logits = outputs.get("aux_logits", {})
        if self.use_aux_loss and isinstance(aux_logits, dict) and aux_logits:
            aux_terms = []
            for idx, key in enumerate(("sensor", "visual")):
                if key not in aux_logits:
                    continue
                m = modality_mask[:, idx].to(logits.dtype)
                denom = m.sum()
                if denom.item() >= 1.0:
                    ce_vec = F.cross_entropy(
                        aux_logits[key],
                        targets,
                        weight=w,
                        reduction="none",
                        label_smoothing=self.label_smoothing,
                    )
                    aux_terms.append((ce_vec * m).sum() / denom)
            if aux_terms:
                loss_aux = sum(aux_terms) / float(len(aux_terms))
                total = total + self.aux_loss_weight * loss_aux
                stats["loss_aux"] = float(loss_aux.detach().item())

        u_filled = outputs.get("u_filled")
        if (
            self.use_uq_loss
            and self.unc_loss_weight > 0.0
            and isinstance(model, DRQGateNet)
            and model.use_uq_gate
            and isinstance(u_filled, list)
        ):
            loss_unc = model.uq_gate.compute_uncertainty_loss(
                u_filled,
                modality_mask=modality_mask,
                noise_std_range=self.unc_noise_std_range,
            )
            total = total + self.unc_loss_weight * loss_unc
            stats["loss_unc"] = float(loss_unc.detach().item())

        stats["loss_total"] = float(total.detach().item())
        return total, stats


class ONNXInferenceWrapper(nn.Module):
    """Thin tensor-only wrapper returning ``(logits, modality_weights)`` for ONNX export."""

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(
        self,
        sensor: torch.Tensor,
        image: torch.Tensor,
        modality_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        out = self.model(sensor=sensor, image=image, modality_mask=modality_mask)
        return out["logits"], out["modality_weights"]
