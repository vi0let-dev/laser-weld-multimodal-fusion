"""Training, evaluation metrics, calibration, and ONNX export engine package."""

from engine.metrics import (
    apply_temporal_smoothing,
    compute_classification_metrics,
    find_optimal_binary_threshold,
    fit_temperature,
    softmax_numpy,
)
from engine.onnx_export import export_model_to_onnx
from engine.trainer import Trainer, resolve_device, seed_everything

__all__ = [
    "Trainer",
    "apply_temporal_smoothing",
    "compute_classification_metrics",
    "export_model_to_onnx",
    "find_optimal_binary_threshold",
    "fit_temperature",
    "resolve_device",
    "seed_everything",
    "softmax_numpy",
]
