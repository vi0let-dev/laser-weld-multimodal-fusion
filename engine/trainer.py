"""Training, validation, Modality Dropout, EMA debiasing, and resume engine."""

from __future__ import annotations

import copy
import csv
import json
import math
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from data.dataset import SensorStandardizer
from engine.metrics import (
    compute_classification_metrics,
    find_optimal_binary_threshold,
    fit_temperature,
    softmax_numpy,
)
from models.dr_qgate_net import DRQGateNet, MultimodalLoss


def resolve_device(device_spec: str = "auto") -> torch.device:
    """Resolve ``auto | cuda | cpu`` into a concrete ``torch.device``."""
    spec = str(device_spec).strip().lower()
    if spec == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if spec == "cuda" and not torch.cuda.is_available():
        print("[device] CUDA requested but unavailable; falling back to CPU.")
        return torch.device("cpu")
    return torch.device(spec)


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _build_warmup_cosine_scheduler(
    optimizer: torch.optim.Optimizer,
    total_epochs: int,
    warmup_epochs: int,
    base_lr: float,
    min_lr: float,
) -> torch.optim.lr_scheduler.LambdaLR:
    warmup = max(0, min(warmup_epochs, total_epochs))
    min_ratio = min_lr / max(base_lr, 1e-12)

    def lr_lambda(epoch: int) -> float:
        if warmup > 0 and epoch < warmup:
            return float(epoch + 1) / float(warmup)
        if total_epochs <= warmup:
            return 1.0
        progress = float(epoch - warmup) / float(max(total_epochs - warmup, 1))
        progress = min(max(progress, 0.0), 1.0)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_ratio + (1.0 - min_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)


def _apply_modality_dropout(
    sensor: torch.Tensor,
    image: torch.Tensor,
    modality_mask: torch.Tensor,
    drop_prob: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Randomly drop at most one modality per sample during training."""
    if drop_prob <= 0.0:
        return sensor, image, modality_mask
    bsz = sensor.shape[0]
    sensor = sensor.clone()
    image = image.clone()
    mask = modality_mask.clone()

    probs = torch.rand(bsz, device=sensor.device)
    choose_sensor = torch.rand(bsz, device=sensor.device) < 0.5
    drop_s = (probs < drop_prob) & choose_sensor
    drop_v = (probs < drop_prob) & (~choose_sensor)

    if drop_s.any():
        sensor[drop_s] = 0.0
        mask[drop_s, 0] = 0.0
    if drop_v.any():
        image[drop_v] = 0.0
        mask[drop_v, 1] = 0.0
    return sensor, image, mask


class ModelEMA:
    """Exponential Moving Average copy of model weights for smoother evaluation."""

    def __init__(self, model: nn.Module, decay: float = 0.995) -> None:
        self.ema = copy.deepcopy(model).eval()
        self.decay = float(decay)
        for p in self.ema.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        msd = model.state_dict()
        for k, v in self.ema.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(self.decay).add_(msd[k].detach(), alpha=1.0 - self.decay)
            else:
                v.copy_(msd[k])

    def state_dict(self) -> Dict[str, Any]:
        return self.ema.state_dict()

    def load_state_dict(self, state_dict: Dict[str, Any]) -> None:
        self.ema.load_state_dict(state_dict)


class Trainer:
    """Self-contained Trainer supporting Modality Dropout, ModelEMA, grad accum, and resume."""

    def __init__(
        self,
        model: nn.Module,
        cfg: Dict[str, Any],
        device: torch.device,
        output_dir: str | Path,
        standardizer: Optional[SensorStandardizer] = None,
        class_weights: Optional[Sequence[float]] = None,
    ) -> None:
        self.model = model.to(device)
        self.cfg = cfg
        self.device = device
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.standardizer = standardizer
        self.class_weights: Optional[List[float]] = (
            [float(x) for x in class_weights] if class_weights is not None else None
        )

        tcfg = cfg["train"]
        mcfg = cfg["model"]
        self.model_name = str(mcfg["name"]).lower()
        self.num_classes = int(mcfg["num_classes"])
        self.label_names = list(tcfg.get("label_names", ["normal", "anomaly"]))

        self.epochs = int(tcfg["epochs"])
        self.lr = float(tcfg["lr"])
        self.min_lr = float(tcfg.get("min_lr", 1e-5))
        self.warmup_epochs = int(tcfg.get("warmup_epochs", 3))
        self.grad_clip_norm = float(tcfg.get("grad_clip_norm", 1.0))
        self.log_interval = int(tcfg.get("log_interval", 10))
        self.grad_accum_steps = max(1, int(tcfg.get("grad_accum_steps", 1)))
        self.use_model_ema = bool(tcfg.get("use_model_ema", True))
        self.model_ema_decay = float(tcfg.get("model_ema_decay", 0.995))
        self.calibrate_on_val = bool(tcfg.get("calibrate_on_val", True))
        self.early_stopping_patience = int(tcfg.get("early_stopping_patience", 0))
        self.early_stopping_min_delta = float(tcfg.get("early_stopping_min_delta", 1e-4))
        self.modality_dropout_prob = (
            float(tcfg.get("modality_dropout_prob", 0.2))
            if self.model_name == "dr_qgate_net"
            else 0.0
        )

        # Enable CUDA AMP automatically only when running on CUDA
        self.use_amp = bool(tcfg.get("amp", False)) and self.device.type == "cuda"
        self.scaler = torch.amp.GradScaler("cuda", enabled=self.use_amp)

        self.ema: Optional[ModelEMA] = (
            ModelEMA(self.model, decay=self.model_ema_decay) if self.use_model_ema else None
        )

        self.criterion = MultimodalLoss(
            label_smoothing=float(tcfg.get("label_smoothing", 0.05)),
            aux_loss_weight=float(tcfg.get("aux_loss_weight", 0.30)),
            unc_loss_weight=float(tcfg.get("unc_loss_weight", 0.15)),
            unc_noise_std_range=tuple(mcfg.get("unc_noise_std_range", (0.05, 0.50))),
            use_aux_loss=bool(mcfg.get("use_aux_loss", True)),
            use_uq_loss=bool(mcfg.get("use_uq_gate", True)),
            class_weights=self.class_weights,
        )
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.lr,
            weight_decay=float(tcfg.get("weight_decay", 2e-2)),
        )
        self.scheduler = _build_warmup_cosine_scheduler(
            self.optimizer,
            total_epochs=self.epochs,
            warmup_epochs=self.warmup_epochs,
            base_lr=self.lr,
            min_lr=self.min_lr,
        )

        self.start_epoch = 0
        self.best_metric = -1.0
        self.best_epoch = -1
        self.epochs_without_improvement = 0
        self.temperature = 1.0
        self.decision_threshold = 0.5
        self.history: List[Dict[str, Any]] = []

    def _checkpoint_payload(
        self,
        epoch: int,
        model_state_override: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        payload: Dict[str, Any] = {
            "epoch": int(epoch),
            "model_name": self.model_name,
            "model_state_dict": (
                model_state_override
                if model_state_override is not None
                else self.model.state_dict()
            ),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "scaler_state_dict": self.scaler.state_dict(),
            "best_metric": float(self.best_metric),
            "best_epoch": int(self.best_epoch),
            "epochs_without_improvement": int(self.epochs_without_improvement),
            "temperature": float(self.temperature),
            "decision_threshold": float(self.decision_threshold),
            "class_weights": self.class_weights,
            "cfg": self.cfg,
            "standardizer": self.standardizer.to_dict() if self.standardizer else None,
            "label_names": self.label_names,
            "history": self.history,
        }
        if self.ema is not None:
            payload["ema_state_dict"] = self.ema.state_dict()
        return payload

    def save_checkpoint(
        self,
        filename: str,
        epoch: int,
        model_state_override: Optional[Dict[str, Any]] = None,
    ) -> Path:
        path = self.output_dir / filename
        torch.save(
            self._checkpoint_payload(epoch, model_state_override=model_state_override), path
        )
        return path

    def load_checkpoint(self, ckpt_path: str | Path) -> None:
        ckpt = torch.load(ckpt_path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(ckpt["model_state_dict"])
        if self.ema is not None:
            if "ema_state_dict" in ckpt:
                self.ema.load_state_dict(ckpt["ema_state_dict"])
            else:
                self.ema.load_state_dict(ckpt["model_state_dict"])
        if "optimizer_state_dict" in ckpt:
            self.optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if "scheduler_state_dict" in ckpt:
            self.scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        if "scaler_state_dict" in ckpt and self.use_amp:
            self.scaler.load_state_dict(ckpt["scaler_state_dict"])
        self.start_epoch = int(ckpt.get("epoch", -1)) + 1
        self.best_metric = float(ckpt.get("best_metric", -1.0))
        self.best_epoch = int(ckpt.get("best_epoch", -1))
        self.epochs_without_improvement = int(ckpt.get("epochs_without_improvement", 0))
        self.temperature = float(ckpt.get("temperature", 1.0))
        self.decision_threshold = float(ckpt.get("decision_threshold", 0.5))
        self.history = list(ckpt.get("history", []))
        if ckpt.get("standardizer") is not None and self.standardizer is None:
            self.standardizer = SensorStandardizer.from_dict(ckpt["standardizer"])
        print(
            f"[resume] Loaded {ckpt_path} | next_epoch={self.start_epoch} | "
            f"best_macro_f1={self.best_metric:.4f} | T={self.temperature:.3f} | "
            f"thr={self.decision_threshold:.2f}"
        )

    def _save_history(self) -> None:
        json_path = self.output_dir / "metrics_history.json"
        with json_path.open("w", encoding="utf-8") as fh:
            json.dump(self.history, fh, indent=2, ensure_ascii=False)

        if not self.history:
            return
        csv_path = self.output_dir / "metrics_history.csv"
        fieldnames = [
            "epoch",
            "lr",
            "train_loss",
            "train_macro_f1",
            "train_accuracy",
            "val_loss",
            "val_macro_f1",
            "val_accuracy",
            "val_auroc",
            "val_ece",
        ]
        with csv_path.open("w", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
            writer.writeheader()
            for row in self.history:
                writer.writerow(row)

    def train_one_epoch(
        self,
        loader: DataLoader,
        epoch: int,
        max_batches: Optional[int] = None,
    ) -> Dict[str, object]:
        self.model.train()
        total_loss = 0.0
        n_steps = 0
        all_true: List[np.ndarray] = []
        all_prob: List[np.ndarray] = []

        total_batches = len(loader) if max_batches is None else min(len(loader), max_batches)
        self.optimizer.zero_grad(set_to_none=True)

        for step, batch in enumerate(loader):
            if max_batches is not None and step >= max_batches:
                break
            sensor = batch["sensor"].to(self.device)
            image = batch["image"].to(self.device)
            mask = batch["modality_mask"].to(self.device)
            targets = batch["label"].to(self.device)

            sensor, image, mask = _apply_modality_dropout(
                sensor, image, mask, self.modality_dropout_prob
            )

            with torch.amp.autocast(device_type=self.device.type, enabled=self.use_amp):
                outputs = self.model(sensor=sensor, image=image, modality_mask=mask)
                loss, loss_stats = self.criterion(self.model, outputs, targets, mask)
                loss_scaled = loss / float(self.grad_accum_steps)

            if self.use_amp:
                self.scaler.scale(loss_scaled).backward()
            else:
                loss_scaled.backward()

            should_step = ((step + 1) % self.grad_accum_steps == 0) or (
                step + 1 == total_batches
            )
            if should_step:
                if self.use_amp:
                    self.scaler.unscale_(self.optimizer)
                    if self.grad_clip_norm > 0:
                        torch.nn.utils.clip_grad_norm_(
                            self.model.parameters(), self.grad_clip_norm
                        )
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    if self.grad_clip_norm > 0:
                        torch.nn.utils.clip_grad_norm_(
                            self.model.parameters(), self.grad_clip_norm
                        )
                    self.optimizer.step()
                self.optimizer.zero_grad(set_to_none=True)
                if self.ema is not None:
                    self.ema.update(self.model)

            # Update EMA dependency prior buffer during training (frozen at eval/ONNX)
            if isinstance(self.model, DRQGateNet):
                aux = outputs.get("aux_logits", {})
                if isinstance(aux, dict) and "sensor" in aux and "visual" in aux:
                    self.model.uq_gate.update_ema_alpha(
                        outputs["logits"], [aux["sensor"], aux["visual"]], mask
                    )

            total_loss += float(loss_stats["loss_total"])
            n_steps += 1
            probs = torch.softmax(outputs["logits"].detach().float(), dim=-1).cpu().numpy()
            all_prob.append(probs)
            all_true.append(targets.detach().cpu().numpy())

            if self.log_interval > 0 and (step + 1) % self.log_interval == 0:
                print(
                    f"  [epoch {epoch + 1} step {step + 1}] "
                    f"loss={loss_stats['loss_total']:.4f}"
                )

        y_true = np.concatenate(all_true, axis=0) if all_true else np.array([])
        y_prob = np.concatenate(all_prob, axis=0) if all_prob else np.zeros((0, self.num_classes))
        metrics = compute_classification_metrics(y_true, y_prob, num_classes=self.num_classes)
        metrics["loss"] = total_loss / max(n_steps, 1)
        return metrics

    @torch.no_grad()
    def _collect_eval_outputs(
        self,
        loader: DataLoader,
        max_batches: Optional[int] = None,
        eval_model: Optional[nn.Module] = None,
    ) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], float]:
        net = self.model if eval_model is None else eval_model
        net.eval()
        total_loss = 0.0
        n_steps = 0
        all_true: List[np.ndarray] = []
        all_logits: List[np.ndarray] = []
        all_weights: List[np.ndarray] = []

        for step, batch in enumerate(loader):
            if max_batches is not None and step >= max_batches:
                break
            sensor = batch["sensor"].to(self.device)
            image = batch["image"].to(self.device)
            mask = batch["modality_mask"].to(self.device)
            targets = batch["label"].to(self.device)

            with torch.amp.autocast(device_type=self.device.type, enabled=self.use_amp):
                outputs = net(sensor=sensor, image=image, modality_mask=mask)
                _, loss_stats = self.criterion(net, outputs, targets, mask)

            total_loss += float(loss_stats["loss_total"])
            n_steps += 1
            all_logits.append(outputs["logits"].float().cpu().numpy())
            all_true.append(targets.cpu().numpy())
            all_weights.append(outputs["modality_weights"].float().cpu().numpy())

        y_true = np.concatenate(all_true, axis=0) if all_true else np.array([], dtype=np.int64)
        logits = (
            np.concatenate(all_logits, axis=0)
            if all_logits
            else np.zeros((0, self.num_classes), dtype=np.float32)
        )
        mw = np.concatenate(all_weights, axis=0) if all_weights else None
        avg_loss = total_loss / max(n_steps, 1)
        return y_true, logits, mw, avg_loss

    @torch.no_grad()
    def evaluate(
        self,
        loader: DataLoader,
        max_batches: Optional[int] = None,
        eval_model: Optional[nn.Module] = None,
        temperature: float = 1.0,
        decision_threshold: Optional[float] = None,
    ) -> Dict[str, object]:
        y_true, logits, mw, avg_loss = self._collect_eval_outputs(
            loader, max_batches=max_batches, eval_model=eval_model
        )
        y_prob = (
            softmax_numpy(logits, temperature=temperature)
            if len(y_true) > 0
            else np.zeros((0, self.num_classes), dtype=np.float64)
        )
        metrics = compute_classification_metrics(
            y_true,
            y_prob,
            num_classes=self.num_classes,
            modality_weights=mw,
            decision_threshold=decision_threshold,
        )
        metrics["loss"] = avg_loss
        return metrics

    def fit(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        test_loader: Optional[DataLoader] = None,
        fast_dev_run: bool = False,
        target_epochs: Optional[int] = None,
    ) -> Dict[str, Any]:
        total_epochs = self.epochs if target_epochs is None else int(target_epochs)
        max_batches = 2 if fast_dev_run else None
        last_completed_epoch = self.start_epoch - 1

        if self.start_epoch >= total_epochs:
            print(
                f"[train] Already reached epoch {self.start_epoch} >= target_epochs {total_epochs}."
            )
            return {
                "best_metric": self.best_metric,
                "temperature": self.temperature,
                "decision_threshold": self.decision_threshold,
                "history": self.history,
            }

        early_stopped = False
        for epoch in range(self.start_epoch, total_epochs):
            last_completed_epoch = epoch
            cur_lr = float(self.optimizer.param_groups[0]["lr"])
            tr = self.train_one_epoch(train_loader, epoch=epoch, max_batches=max_batches)
            eval_net = self.ema.ema if self.ema is not None else self.model
            va = self.evaluate(val_loader, max_batches=max_batches, eval_model=eval_net)
            self.scheduler.step()

            val_f1 = float(va["macro_f1"])
            row = {
                "epoch": epoch,
                "lr": cur_lr,
                "train_loss": float(tr["loss"]),
                "train_macro_f1": float(tr["macro_f1"]),
                "train_accuracy": float(tr["accuracy"]),
                "val_loss": float(va["loss"]),
                "val_macro_f1": val_f1,
                "val_accuracy": float(va["accuracy"]),
                "val_auroc": va["auroc"],
                "val_ece": float(va["ece"]),
                "val_mean_modality_weights": va.get("mean_modality_weights"),
            }
            self.history.append(row)
            self._save_history()

            is_best = (self.best_metric < 0.0) or (
                val_f1 > self.best_metric + self.early_stopping_min_delta
            )
            if is_best:
                self.best_metric = val_f1
                self.best_epoch = epoch
                self.epochs_without_improvement = 0
            else:
                self.epochs_without_improvement += 1

            self.save_checkpoint("last.pt", epoch)
            if is_best:
                self.save_checkpoint(
                    "best.pt", epoch, model_state_override=eval_net.state_dict()
                )

            mw_str = ""
            if "mean_modality_weights" in va:
                mw = va["mean_modality_weights"]
                mw_str = f" | w=[{mw[0]:.3f}, {mw[1]:.3f}]"
            print(
                f"[epoch {epoch + 1}/{total_epochs}] lr={cur_lr:.2e} | "
                f"train_loss={tr['loss']:.4f} f1={tr['macro_f1']:.4f} | "
                f"val_loss={va['loss']:.4f} f1={val_f1:.4f} acc={va['accuracy']:.4f} "
                f"ece={va['ece']:.4f}{mw_str} {'*BEST*' if is_best else ''}"
            )

            if (
                not fast_dev_run
                and self.early_stopping_patience > 0
                and self.epochs_without_improvement >= self.early_stopping_patience
            ):
                early_stopped = True
                print(
                    f"[early_stop] No val Macro-F1 improvement > {self.early_stopping_min_delta} "
                    f"for {self.early_stopping_patience} consecutive epochs. "
                    f"Stopping at epoch {epoch + 1} (best epoch {self.best_epoch + 1}, "
                    f"best_f1={self.best_metric:.4f})."
                )
                break

        best_ckpt_path = self.output_dir / "best.pt"
        if best_ckpt_path.exists():
            best_ckpt = torch.load(
                best_ckpt_path, map_location=self.device, weights_only=False
            )
            self.model.load_state_dict(best_ckpt["model_state_dict"])
            best_state = best_ckpt["model_state_dict"]
            saved_best_epoch = int(best_ckpt.get("epoch", self.best_epoch))

            if self.calibrate_on_val and val_loader is not None:
                val_true, val_logits, _, _ = self._collect_eval_outputs(
                    val_loader, max_batches=max_batches, eval_model=self.model
                )
                if len(np.unique(val_true)) >= 2:
                    self.temperature = fit_temperature(val_logits, val_true)
                    val_cal_probs = softmax_numpy(val_logits, temperature=self.temperature)
                    if self.num_classes == 2:
                        self.decision_threshold, val_cal_f1 = find_optimal_binary_threshold(
                            val_true, val_cal_probs[:, 1]
                        )
                        print(
                            f"[calibrate] Validation fitted temperature={self.temperature:.4f} | "
                            f"optimal_threshold={self.decision_threshold:.2f} | "
                            f"val_cal_macro_f1={val_cal_f1:.4f}"
                        )
                    else:
                        print(
                            f"[calibrate] Validation fitted temperature={self.temperature:.4f}"
                        )
                else:
                    print(
                        "[calibrate] Skipped calibration (fewer than 2 classes in validation batch)."
                    )
                self.save_checkpoint(
                    "best.pt", saved_best_epoch, model_state_override=best_state
                )

        summary: Dict[str, Any] = {
            "model_name": self.model_name,
            "best_val_macro_f1": self.best_metric,
            "best_epoch": self.best_epoch,
            "last_epoch": last_completed_epoch,
            "early_stopped": early_stopped,
            "temperature": float(self.temperature),
            "decision_threshold": float(self.decision_threshold),
            "class_weights": self.class_weights,
            "label_names": self.label_names,
            "best_checkpoint": str(best_ckpt_path),
            "last_checkpoint": str(self.output_dir / "last.pt"),
        }
        if test_loader is not None and best_ckpt_path.exists():
            te_true, te_logits, te_mw, te_loss = self._collect_eval_outputs(
                test_loader, max_batches=max_batches, eval_model=self.model
            )
            te_raw_probs = (
                softmax_numpy(te_logits, temperature=1.0)
                if len(te_true) > 0
                else np.zeros((0, self.num_classes), dtype=np.float64)
            )
            te_raw = compute_classification_metrics(
                te_true,
                te_raw_probs,
                num_classes=self.num_classes,
                modality_weights=te_mw,
                decision_threshold=0.5 if self.num_classes == 2 else None,
            )
            te_raw["loss"] = te_loss

            te_cal_probs = (
                softmax_numpy(te_logits, temperature=self.temperature)
                if len(te_true) > 0
                else np.zeros((0, self.num_classes), dtype=np.float64)
            )
            te = compute_classification_metrics(
                te_true,
                te_cal_probs,
                num_classes=self.num_classes,
                modality_weights=te_mw,
                decision_threshold=self.decision_threshold if self.num_classes == 2 else None,
            )
            te["loss"] = te_loss
            summary["test_metrics_uncalibrated"] = te_raw
            summary["test_metrics"] = te
            print(
                f"[test raw] T=1.000 thr=0.50 | loss={te_raw['loss']:.4f} "
                f"f1={te_raw['macro_f1']:.4f} acc={te_raw['accuracy']:.4f} "
                f"auroc={te_raw['auroc']} ece={te_raw['ece']:.4f}"
            )
            print(
                f"[test cal] T={self.temperature:.3f} thr={self.decision_threshold:.2f} | "
                f"loss={te['loss']:.4f} f1={te['macro_f1']:.4f} acc={te['accuracy']:.4f} "
                f"auroc={te['auroc']} ece={te['ece']:.4f}"
            )

        with (self.output_dir / "summary.json").open("w", encoding="utf-8") as fh:
            json.dump(summary, fh, indent=2, ensure_ascii=False)
        return summary
