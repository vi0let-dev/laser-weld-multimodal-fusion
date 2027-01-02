"""ONNX Opset-17 static-graph export and ONNX Runtime parity verification."""

from __future__ import annotations

import inspect
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn

from models.dr_qgate_net import ONNXInferenceWrapper


def export_model_to_onnx(
    model: nn.Module,
    output_path: str | Path,
    sensor_shape: Tuple[int, int, int] = (1, 3, 512),
    image_shape: Tuple[int, int, int, int] = (1, 3, 512, 512),
    opset_version: int = 17,
    tolerance: float = 1e-4,
) -> Dict[str, Any]:
    """Export model to ONNX and verify graph validity + ORT numerical parity."""
    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    wrapper = ONNXInferenceWrapper(model).cpu().eval()
    rng = torch.Generator().manual_seed(0)
    sensor = torch.randn(sensor_shape, generator=rng, dtype=torch.float32)
    image = torch.randn(image_shape, generator=rng, dtype=torch.float32)
    mask = torch.ones((sensor_shape[0], 2), dtype=torch.float32)

    with torch.no_grad():
        pt_logits, pt_weights = wrapper(sensor, image, mask)

    export_kwargs: Dict[str, Any] = {
        "input_names": ["sensor", "image", "modality_mask"],
        "output_names": ["logits", "modality_weights"],
        "opset_version": int(opset_version),
        "do_constant_folding": True,
        "dynamic_axes": {
            "sensor": {0: "batch"},
            "image": {0: "batch"},
            "modality_mask": {0: "batch"},
            "logits": {0: "batch"},
            "modality_weights": {0: "batch"},
        },
    }
    sig = inspect.signature(torch.onnx.export)
    if "dynamo" in sig.parameters:
        export_kwargs["dynamo"] = False

    torch.onnx.export(wrapper, (sensor, image, mask), str(out_file), **export_kwargs)

    # Structural check
    onnx_model = onnx.load(str(out_file))
    onnx.checker.check_model(onnx_model)

    # ONNX Runtime numerical parity check (full + missing-visual mask)
    session = ort.InferenceSession(str(out_file), providers=["CPUExecutionProvider"])
    ort_logits, ort_weights = session.run(
        None,
        {
            "sensor": sensor.numpy(),
            "image": image.numpy(),
            "modality_mask": mask.numpy(),
        },
    )
    diff_logits = float(np.max(np.abs(pt_logits.numpy() - ort_logits)))
    diff_weights = float(np.max(np.abs(pt_weights.numpy() - ort_weights)))
    max_diff = max(diff_logits, diff_weights)

    # Also verify missing-image mask parity
    mask_miss = np.array([[1.0, 0.0]], dtype=np.float32)
    if sensor_shape[0] > 1:
        mask_miss = np.repeat(mask_miss, sensor_shape[0], axis=0)
    with torch.no_grad():
        pt_l_miss, pt_w_miss = wrapper(sensor, torch.zeros_like(image), torch.from_numpy(mask_miss))
    ort_l_miss, ort_w_miss = session.run(
        None,
        {
            "sensor": sensor.numpy(),
            "image": np.zeros(image_shape, dtype=np.float32),
            "modality_mask": mask_miss,
        },
    )
    diff_miss = float(
        max(
            np.max(np.abs(pt_l_miss.numpy() - ort_l_miss)),
            np.max(np.abs(pt_w_miss.numpy() - ort_w_miss)),
        )
    )

    if max(max_diff, diff_miss) > tolerance:
        raise AssertionError(
            f"ONNX parity check failed: max_diff={max(max_diff, diff_miss):.6e} > {tolerance:.6e}"
        )

    return {
        "onnx_path": str(out_file),
        "opset_version": int(opset_version),
        "file_size_bytes": int(out_file.stat().st_size),
        "max_abs_diff_logits": diff_logits,
        "max_abs_diff_weights": diff_weights,
        "max_abs_diff_missing_visual": diff_miss,
        "tolerance": float(tolerance),
        "passed": True,
    }
