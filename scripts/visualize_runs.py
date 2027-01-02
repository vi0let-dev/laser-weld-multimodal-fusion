"""Generate visual analysis plots and summary tables from saved training/inference outputs."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

DEFAULT_CLASS_NAMES = ["normal", "anomaly"]


def _load_json(path: Path) -> Optional[Any]:
    if not path.is_file():
        return None
    try:
        with path.open("r", encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, json.JSONDecodeError) as exc:
        print(f"[visualize] Warning: failed to read {path}: {exc}")
        return None


def _resolve_label_names(run_dir: Path, summary: Dict[str, Any]) -> List[str]:
    names = summary.get("label_names")
    if isinstance(names, list) and names:
        return [str(x) for x in names]
    cfg_path = run_dir / "resolved_config.yaml"
    if cfg_path.is_file():
        try:
            cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
            cfg_names = cfg.get("train", {}).get("label_names")
            if isinstance(cfg_names, list) and cfg_names:
                return [str(x) for x in cfg_names]
        except (OSError, yaml.YAMLError):
            pass
    return list(DEFAULT_CLASS_NAMES)


def _discover_runs(runs_dir: Path) -> List[Path]:
    if not runs_dir.is_dir():
        return []
    discovered: List[Path] = []
    for child in sorted(runs_dir.iterdir()):
        if not child.is_dir():
            continue
        if (child / "metrics_history.json").is_file() or (child / "summary.json").is_file():
            discovered.append(child)
    return discovered


def _plot_training_curves(run_name: str, history: List[Dict[str, Any]], out_path: Path) -> None:
    epochs = [int(r.get("epoch", i)) + 1 for i, r in enumerate(history)]
    train_loss = [float(r.get("train_loss", np.nan)) for r in history]
    val_loss = [float(r.get("val_loss", np.nan)) for r in history]
    train_f1 = [float(r.get("train_macro_f1", np.nan)) for r in history]
    val_f1 = [float(r.get("val_macro_f1", np.nan)) for r in history]
    val_acc = [float(r.get("val_accuracy", np.nan)) for r in history]
    val_ece = [float(r.get("val_ece", np.nan)) for r in history]
    lrs = [float(r.get("lr", np.nan)) for r in history]

    auroc_epochs: List[int] = []
    auroc_vals: List[float] = []
    for ep, r in zip(epochs, history):
        val = r.get("val_auroc")
        if val is not None:
            auroc_epochs.append(ep)
            auroc_vals.append(float(val))

    w_epochs: List[int] = []
    w_sensor: List[float] = []
    w_visual: List[float] = []
    for ep, r in zip(epochs, history):
        mw = r.get("val_mean_modality_weights")
        if isinstance(mw, list) and len(mw) >= 2 and mw[0] is not None and mw[1] is not None:
            w_epochs.append(ep)
            w_sensor.append(float(mw[0]))
            w_visual.append(float(mw[1]))

    best_idx = int(np.nanargmax(val_f1)) if any(np.isfinite(val_f1)) else None
    best_ep = epochs[best_idx] if best_idx is not None else None
    best_f1 = val_f1[best_idx] if best_idx is not None else None

    fig, axes = plt.subplots(2, 2, figsize=(12, 8), dpi=150)
    fig.suptitle(f"Training Curves — {run_name}", fontsize=13, fontweight="bold")

    ax = axes[0, 0]
    ax.plot(epochs, train_loss, label="Train Loss", linewidth=1.8)
    ax.plot(epochs, val_loss, label="Val Loss", linewidth=1.8)
    if best_ep is not None:
        ax.axvline(best_ep, color="tab:green", linestyle="--", alpha=0.7, label=f"Best Ep {best_ep}")
    ax.set_title("Loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    ax = axes[0, 1]
    ax.plot(epochs, train_f1, label="Train Macro-F1", linewidth=1.6, alpha=0.85)
    ax.plot(epochs, val_f1, label="Val Macro-F1", linewidth=2.0)
    ax.plot(epochs, val_acc, label="Val Accuracy", linewidth=1.5, linestyle="--")
    if best_ep is not None and best_f1 is not None:
        ax.scatter([best_ep], [best_f1], color="tab:red", zorder=5, s=36)
        ax.annotate(
            f"Best: {best_f1:.4f} (ep {best_ep})",
            xy=(best_ep, best_f1),
            xytext=(8, -14),
            textcoords="offset points",
            fontsize=8,
            color="tab:red",
        )
    ax.set_title("Macro-F1 & Accuracy")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Score")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    ax = axes[1, 0]
    lines = []
    labels = []
    if auroc_vals:
        l1 = ax.plot(auroc_epochs, auroc_vals, color="tab:blue", linewidth=1.8, label="Val AUROC")
        lines.extend(l1)
        labels.append("Val AUROC")
        ax.set_ylabel("AUROC", color="tab:blue")
        ax.tick_params(axis="y", labelcolor="tab:blue")
    ax.set_title("Val AUROC & ECE")
    ax.set_xlabel("Epoch")
    ax.grid(True, alpha=0.3)

    ax_r = ax.twinx()
    l2 = ax_r.plot(epochs, val_ece, color="tab:orange", linewidth=1.8, linestyle="--", label="Val ECE")
    lines.extend(l2)
    labels.append("Val ECE")
    ax_r.set_ylabel("ECE (lower is better)", color="tab:orange")
    ax_r.tick_params(axis="y", labelcolor="tab:orange")
    if lines:
        ax.legend(lines, labels, fontsize=8, loc="best")

    ax = axes[1, 1]
    if w_epochs:
        ax.plot(w_epochs, w_sensor, label="Sensor Weight", linewidth=1.8)
        ax.plot(w_epochs, w_visual, label="Visual Weight", linewidth=1.8)
        ax.set_ylim(0.0, 1.0)
        ax.set_title("Mean Modality Weights (Val)")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Weight")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)
    else:
        ax.plot(epochs, lrs, color="tab:purple", linewidth=1.8, label="Learning Rate")
        ax.set_title("Learning Rate Schedule")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("LR")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8)

    fig.tight_layout(rect=(0, 0, 1, 0.95))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _plot_confusion_matrix(
    run_name: str,
    test_metrics: Dict[str, Any],
    label_names: List[str],
    out_path: Path,
) -> None:
    cm = np.asarray(test_metrics["confusion_matrix"], dtype=np.float64)
    if cm.ndim != 2 or cm.size == 0:
        return
    row_sums = np.maximum(cm.sum(axis=1, keepdims=True), 1.0)
    cm_norm = cm / row_sums

    n_cls = cm.shape[0]
    names = label_names[:n_cls] if len(label_names) >= n_cls else [f"Class {i}" for i in range(n_cls)]

    fig, ax = plt.subplots(figsize=(5.8, 5.0), dpi=150)
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=1.0)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax.set_xticks(range(n_cls))
    ax.set_yticks(range(n_cls))
    ax.set_xticklabels(names)
    ax.set_yticklabels(names)
    ax.set_xlabel("Predicted Label")
    ax.set_ylabel("True Label")

    for i in range(n_cls):
        for j in range(n_cls):
            val = int(round(cm[i, j]))
            pct = cm_norm[i, j] * 100.0
            txt_color = "white" if cm_norm[i, j] > 0.55 else "black"
            ax.text(j, i, f"{val}\n({pct:.1f}%)", ha="center", va="center", color=txt_color, fontsize=9)

    parts = []
    for k, label in (("accuracy", "Acc"), ("macro_f1", "F1"), ("auroc", "AUROC"), ("ece", "ECE")):
        v = test_metrics.get(k)
        if v is not None:
            parts.append(f"{label}={float(v):.4f}")
    ax.set_title(f"Test Confusion Matrix — {run_name}\n{' | '.join(parts)}", fontsize=10)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _find_contiguous_spans(times: List[float], flags: List[bool]) -> List[tuple[float, float]]:
    spans: List[tuple[float, float]] = []
    in_span = False
    start = 0.0
    for i, flag in enumerate(flags):
        if flag and not in_span:
            in_span = True
            start = times[i]
        elif not flag and in_span:
            in_span = False
            spans.append((start, times[i - 1]))
    if in_span and times:
        spans.append((start, times[-1]))
    return spans


def _plot_inference_timeline(run_name: str, infer_data: Dict[str, Any], out_path: Path) -> None:
    preds = infer_data.get("predictions") or []
    if not preds:
        return
    times = [float(p.get("timestamp_s", 0.0)) for p in preds]
    class_keys = list((preds[0].get("probabilities") or {}).keys()) or list(DEFAULT_CLASS_NAMES)
    is_binary_anomaly = "anomaly" in class_keys

    w_sensor = []
    w_visual = []
    for p in preds:
        mw = p.get("modality_weights") or [np.nan, np.nan]
        w_sensor.append(float(mw[0]) if len(mw) > 0 else np.nan)
        w_visual.append(float(mw[1]) if len(mw) > 1 else np.nan)

    entity_id = infer_data.get("episode_id") or "episode"
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10.5, 6.4), dpi=150, sharex=True)
    fig.suptitle(
        f"Inference Timeline ({entity_id}) — {run_name}",
        fontsize=12,
        fontweight="bold",
    )

    if is_binary_anomaly:
        p_anom = [float((p.get("probabilities") or {}).get("anomaly", 0.0)) for p in preds]
        gt_flags = [str(p.get("gt_label") or "").lower() == "anomaly" for p in preds]
        spans = _find_contiguous_spans(times, gt_flags)
        for s_idx, (s_lo, s_hi) in enumerate(spans):
            if s_hi <= s_lo:
                s_hi = s_lo + 0.1
            ax1.axvspan(
                s_lo,
                s_hi,
                color="tab:red",
                alpha=0.18,
                label="GT Anomaly Span" if s_idx == 0 else None,
            )
        thr = float(infer_data.get("decision_threshold", 0.5))
        ax1.plot(times, p_anom, color="tab:blue", linewidth=1.9, marker="o", markersize=2.8, label="P(anomaly)")
        ax1.axhline(thr, color="tab:gray", linestyle="--", linewidth=1.1, label=f"Threshold = {thr:.2f}")
        ax1.set_ylabel("Anomaly Probability")
        ax1.set_title("Per-Frame Anomaly Probability vs. Ground-Truth Anomaly Spans")
    else:
        for cname in class_keys:
            probs = [float((p.get("probabilities") or {}).get(cname, 0.0)) for p in preds]
            ax1.plot(times, probs, linewidth=1.8, marker="o", markersize=3, label=f"P({cname})")
        ax1.set_ylabel("Class Probability")
        ax1.set_title("Multimodal Class Probabilities Over Episode Time Range")

    ax1.set_ylim(-0.05, 1.05)
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=8, loc="best")

    ax2.plot(times, w_sensor, label="Sensor Weight", linewidth=1.7)
    ax2.plot(times, w_visual, label="Visual Weight", linewidth=1.7)
    ax2.set_ylim(-0.05, 1.05)
    ax2.set_xlabel("Timestamp (s)")
    ax2.set_ylabel("Modality Weight")
    ax2.set_title("Dynamic Modality Weights Over Time")
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=8, loc="best")

    fig.tight_layout(rect=(0, 0, 1, 0.94))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def _fmt_float(val: Any) -> str:
    if val is None:
        return ""
    try:
        f = float(val)
        return f"{f:.4f}" if np.isfinite(f) else ""
    except (TypeError, ValueError):
        return ""


def _write_summary_tables(rows: List[Dict[str, Any]], out_dir: Path) -> List[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "run_name",
        "model_name",
        "best_val_macro_f1",
        "test_macro_f1",
        "test_accuracy",
        "test_auroc",
        "test_ece",
        "sensor_weight",
        "visual_weight",
    ]
    csv_path = out_dir / "runs_summary.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fieldnames})

    md_path = out_dir / "runs_summary.md"
    lines = [
        "| Run | Model | Best Val F1 | Test F1 | Test Acc | Test AUROC | Test ECE | Sensor W | Visual W |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in rows:
        lines.append(
            "| {run} | {model} | {vf1} | {tf1} | {acc} | {auc} | {ece} | {sw} | {vw} |".format(
                run=r["run_name"],
                model=r["model_name"],
                vf1=r["best_val_macro_f1"] or "-",
                tf1=r["test_macro_f1"] or "-",
                acc=r["test_accuracy"] or "-",
                auc=r["test_auroc"] or "-",
                ece=r["test_ece"] or "-",
                sw=r["sensor_weight"] or "-",
                vw=r["visual_weight"] or "-",
            )
        )
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return [csv_path, md_path]


def _plot_runs_comparison(
    rows: List[Dict[str, Any]],
    histories: Dict[str, List[Dict[str, Any]]],
    out_path: Path,
) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.2), dpi=150)
    fig.suptitle("Cross-Run Comparison", fontsize=13, fontweight="bold")

    names = [r["run_name"] for r in rows]
    x = np.arange(len(names))
    metrics = [
        ("test_macro_f1", "Test Macro-F1"),
        ("test_accuracy", "Test Accuracy"),
        ("test_auroc", "Test AUROC"),
        ("test_ece", "Test ECE"),
    ]
    width = 0.19
    for idx, (key, label) in enumerate(metrics):
        vals = [float(r[key]) if r[key] != "" else 0.0 for r in rows]
        ax1.bar(x + (idx - 1.5) * width, vals, width=width, label=label)
    ax1.set_xticks(x)
    ax1.set_xticklabels(names, rotation=20, ha="right", fontsize=8)
    ax1.set_ylim(0.0, 1.05)
    ax1.set_ylabel("Score")
    ax1.set_title("Test Metrics")
    ax1.grid(True, axis="y", alpha=0.3)
    ax1.legend(fontsize=8)

    for r in rows:
        name = r["run_name"]
        hist = histories.get(name) or []
        if not hist:
            continue
        epochs = [int(h.get("epoch", i)) + 1 for i, h in enumerate(hist)]
        vf1 = [float(h.get("val_macro_f1", np.nan)) for h in hist]
        ax2.plot(epochs, vf1, linewidth=1.7, label=name)
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Val Macro-F1")
    ax2.set_title("Validation Macro-F1 Curves")
    ax2.grid(True, alpha=0.3)
    ax2.legend(fontsize=8)

    fig.tight_layout(rect=(0, 0, 1, 0.94))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Visualize training runs and inference results.")
    parser.add_argument("--runs_dir", type=str, required=True)
    parser.add_argument("--out_dir", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    runs_dir = Path(args.runs_dir)
    out_dir = Path(args.out_dir) if args.out_dir else runs_dir / "plots"

    run_dirs = _discover_runs(runs_dir)
    if not run_dirs:
        print(f"[visualize] No valid run directories found under: {runs_dir}")
        return

    generated: List[Path] = []
    summary_rows: List[Dict[str, Any]] = []
    histories: Dict[str, List[Dict[str, Any]]] = {}

    for run_dir in run_dirs:
        run_name = run_dir.name
        plots_dir = run_dir / "plots"
        history = _load_json(run_dir / "metrics_history.json")
        summary = _load_json(run_dir / "summary.json") or {}
        if not isinstance(summary, dict):
            summary = {}
        label_names = _resolve_label_names(run_dir, summary)

        if isinstance(history, list) and history:
            histories[run_name] = history
            p_curves = plots_dir / "training_curves.png"
            _plot_training_curves(run_name, history, p_curves)
            generated.append(p_curves)

        test_metrics = summary.get("test_metrics") if isinstance(summary.get("test_metrics"), dict) else {}
        if test_metrics and test_metrics.get("confusion_matrix"):
            p_cm = plots_dir / "confusion_matrix.png"
            _plot_confusion_matrix(run_name, test_metrics, label_names, p_cm)
            generated.append(p_cm)

        for infer_path in sorted(run_dir.glob("infer_range_*.json")):
            infer_data = _load_json(infer_path)
            if isinstance(infer_data, dict) and infer_data.get("predictions"):
                p_tl = plots_dir / "inference_timeline.png"
                _plot_inference_timeline(run_name, infer_data, p_tl)
                generated.append(p_tl)
                break

        best_val = summary.get("best_val_macro_f1")
        if best_val is None and isinstance(history, list) and history:
            vals = [float(r["val_macro_f1"]) for r in history if r.get("val_macro_f1") is not None]
            if vals:
                best_val = max(vals)

        mw = test_metrics.get("mean_modality_weights")
        sw = mw[0] if isinstance(mw, list) and len(mw) >= 2 else None
        vw = mw[1] if isinstance(mw, list) and len(mw) >= 2 else None

        summary_rows.append(
            {
                "run_name": run_name,
                "model_name": str(summary.get("model_name") or run_name),
                "best_val_macro_f1": _fmt_float(best_val),
                "test_macro_f1": _fmt_float(test_metrics.get("macro_f1")),
                "test_accuracy": _fmt_float(test_metrics.get("accuracy")),
                "test_auroc": _fmt_float(test_metrics.get("auroc")),
                "test_ece": _fmt_float(test_metrics.get("ece")),
                "sensor_weight": _fmt_float(sw),
                "visual_weight": _fmt_float(vw),
            }
        )

    generated.extend(_write_summary_tables(summary_rows, out_dir))
    if len(summary_rows) >= 2:
        p_cmp = out_dir / "runs_comparison.png"
        _plot_runs_comparison(summary_rows, histories, p_cmp)
        generated.append(p_cmp)

    print(f"[visualize] Processed {len(run_dirs)} run(s). Generated {len(generated)} artifact(s):")
    for p in generated:
        print(f"  - {p}")


if __name__ == "__main__":
    main()
