"""Unit tests for BotFails-Industrial binary DR-QGateNet, unimodal baselines, >=1K readiness, and ONNX parity."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from engine.onnx_export import export_model_to_onnx
from models import build_model, count_parameters
from models.dr_qgate_net import DRQGateNet, MultimodalLoss
from models.visual_encoder import ExtensibleVisualEncoder


def _base_cfg(name: str = "dr_qgate_net", **model_overrides) -> dict:
    mcfg = {
        "name": name,
        "num_classes": 2,
        "sensor_channels": 12,
        "window_samples": 64,
        "image_channels": 3,
        "image_size": 512,
        "visual_backbone": "custom_hr",
        "pretrained_visual": False,
        "visual_grid_size": 8,
        "aux_image_channels": 3,
        "use_dual_spectrum": False,
        "embed_dim": 128,
        "num_heads": 4,
        "num_bottlenecks": 4,
        "dropout": 0.1,
        "drop_path": 0.05,
        "use_dual_scale": True,
        "use_orthogonal": True,
        "use_bottleneck_ca": True,
        "use_uq_gate": True,
        "use_ema_debias": True,
        "use_aux_loss": True,
    }
    mcfg.update(model_overrides)
    return {"model": mcfg}


@pytest.mark.parametrize(
    "model_name",
    ["sensor_only", "image_only", "dr_qgate_net"],
)
def test_all_models_forward_and_backward(model_name: str) -> None:
    model = build_model(_base_cfg(model_name))
    params = count_parameters(model)
    assert params["total"] > 0
    if model_name == "dr_qgate_net":
        assert 500_000 <= params["total"] <= 4_000_000

    sensor = torch.randn(2, 12, 64)
    image = torch.randn(2, 3, 512, 512)
    mask = torch.ones(2, 2)
    targets = torch.tensor([0, 1], dtype=torch.long)

    out = model(sensor=sensor, image=image, modality_mask=mask)
    assert out["logits"].shape == (2, 2)
    assert out["modality_weights"].shape == (2, 2)
    assert torch.isfinite(out["logits"]).all()

    crit = MultimodalLoss()
    loss, stats = crit(model, out, targets, mask)
    assert torch.isfinite(loss)
    assert "loss_total" in stats
    loss.backward()
    has_grad = any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())
    assert has_grad


def test_high_res_1024_visual_encoder_shape() -> None:
    enc = ExtensibleVisualEncoder(
        image_channels=3,
        embed_dim=128,
        grid_size=8,
        visual_backbone="custom_hr",
    ).eval()
    with torch.no_grad():
        tokens = enc(torch.randn(1, 3, 1024, 1024))
    assert tokens.shape == (1, 64, 128)
    assert torch.isfinite(tokens).all()


def test_frobenius_orthogonality_exact() -> None:
    model = build_model(_base_cfg("dr_qgate_net"))
    assert isinstance(model, DRQGateNet)
    model.eval()
    sensor = torch.randn(2, 12, 64)
    image = torch.randn(2, 3, 512, 512)
    mask = torch.ones(2, 2)
    with torch.no_grad():
        out = model(sensor, image, mask, return_debug=True)
    dbg = out["debug"]
    for s_key, p_key in (("s_s", "p_s"), ("s_v", "p_v")):
        s = dbg[s_key]
        p = dbg[p_key]
        inner = (s * p).sum(dim=(1, 2)).abs()
        denom = (s.norm(dim=(1, 2)) * p.norm(dim=(1, 2))).clamp(min=1e-6)
        cos_frob = inner / denom
        assert float(cos_frob.max().item()) < 1e-4


def test_missing_modality_and_ema_update() -> None:
    model = build_model(_base_cfg("dr_qgate_net"))
    assert isinstance(model, DRQGateNet)
    model.train()
    sensor = torch.randn(2, 12, 64)
    image = torch.randn(2, 3, 512, 512)

    mask_no_img = torch.tensor([[1.0, 0.0]] * 2)
    out = model(sensor, torch.zeros_like(image), mask_no_img)
    assert torch.isfinite(out["logits"]).all()
    assert float(out["modality_weights"][:, 0].min().item()) > 0.99
    assert float(out["modality_weights"][:, 1].max().item()) < 0.01

    mask_no_sen = torch.tensor([[0.0, 1.0]] * 2)
    out_v = model(torch.zeros_like(sensor), image, mask_no_sen)
    assert torch.isfinite(out_v["logits"]).all()
    assert float(out_v["modality_weights"][:, 1].min().item()) > 0.99

    before = model.uq_gate.ema_alpha.clone()
    out_full = model(sensor, image, torch.ones(2, 2))
    model.uq_gate.update_ema_alpha(
        out_full["logits"],
        [out_full["aux_logits"]["sensor"], out_full["aux_logits"]["visual"]],
        torch.ones(2, 2),
    )
    assert torch.isfinite(model.uq_gate.ema_alpha).all()
    assert (model.uq_gate.ema_alpha > 0).all()
    assert not torch.allclose(before, model.uq_gate.ema_alpha)


def test_dual_spectrum_pluggable_interface() -> None:
    model = build_model(_base_cfg("dr_qgate_net", use_dual_spectrum=True, aux_image_channels=3))
    model.eval()
    sensor = torch.randn(2, 12, 64)
    rgb = torch.randn(2, 3, 512, 512)
    aux_rgb = torch.randn(2, 3, 512, 512)
    mask = torch.ones(2, 2)

    with torch.no_grad():
        out_both = model(sensor, rgb, mask, aux_image=aux_rgb, aux_mask=torch.ones(2, 1))
        out_rgb_only = model(sensor, rgb, mask, aux_image=aux_rgb, aux_mask=torch.zeros(2, 1))
        out_no_aux = model(sensor, rgb, mask)

    assert out_both["logits"].shape == (2, 2)
    assert torch.isfinite(out_both["logits"]).all()
    assert torch.allclose(out_rgb_only["logits"], out_no_aux["logits"], atol=1e-5)


def test_dr_qgate_net_onnx_export_and_parity(tmp_path: Path) -> None:
    model = build_model(_base_cfg("dr_qgate_net"))
    onnx_path = tmp_path / "dr_qgate_net.onnx"
    report = export_model_to_onnx(
        model=model,
        output_path=onnx_path,
        sensor_shape=(1, 12, 64),
        image_shape=(1, 3, 512, 512),
        opset_version=17,
        tolerance=1e-4,
    )
    assert report["passed"] is True
    assert onnx_path.exists()
    assert report["max_abs_diff_logits"] < 1e-4
    assert report["max_abs_diff_weights"] < 1e-4
    assert report["max_abs_diff_missing_visual"] < 1e-4
