"""Classification evaluation metrics, confusion matrix plotting, and test runner."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Sequence

import matplotlib.pyplot as plt
import numpy as np

from src.model import load_model_and_class_names
from src.preprocessing import IMG_SIZE


def compute_confusion_matrix(
    y_true: Sequence[int] | np.ndarray,
    y_pred: Sequence[int] | np.ndarray,
    num_classes: int,
) -> np.ndarray:
    """Compute a (num_classes, num_classes) confusion matrix using NumPy."""
    y_t = np.asarray(y_true, dtype=np.int64)
    y_p = np.asarray(y_pred, dtype=np.int64)
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for t, p in zip(y_t, y_p):
        if 0 <= t < num_classes and 0 <= p < num_classes:
            cm[t, p] += 1
    return cm


def compute_classification_metrics(
    y_true: Sequence[int] | np.ndarray,
    y_pred: Sequence[int] | np.ndarray,
    class_names: Sequence[str],
) -> dict[str, Any]:
    """Compute accuracy, per-class, macro, and weighted metrics, and confusion matrix."""
    y_t = np.asarray(y_true, dtype=np.int64)
    y_p = np.asarray(y_pred, dtype=np.int64)
    if y_t.shape != y_p.shape or y_t.size == 0:
        raise ValueError("y_true and y_pred must be non-empty arrays of the same shape.")

    num_classes = len(class_names)
    cm = compute_confusion_matrix(y_t, y_p, num_classes)
    accuracy = float(np.mean(y_t == y_p))

    per_class: dict[str, dict[str, float | int]] = {}
    precisions, recalls, f1s, supports = [], [], [], []

    for idx, name in enumerate(class_names):
        tp = float(cm[idx, idx])
        fp = float(np.sum(cm[:, idx]) - tp)
        fn = float(np.sum(cm[idx, :]) - tp)
        support = int(np.sum(cm[idx, :]))

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (
            (2.0 * precision * recall / (precision + recall))
            if (precision + recall) > 0
            else 0.0
        )

        per_class[name] = {
            "precision": precision,
            "recall": recall,
            "f1_score": f1,
            "support": support,
        }
        precisions.append(precision)
        recalls.append(recall)
        f1s.append(f1)
        supports.append(support)

    total_support = max(sum(supports), 1)
    return {
        "total_evaluated": int(y_t.size),
        "accuracy": accuracy,
        "macro_precision": float(np.mean(precisions)),
        "macro_recall": float(np.mean(recalls)),
        "macro_f1": float(np.mean(f1s)),
        "weighted_precision": float(
            sum(p * s for p, s in zip(precisions, supports)) / total_support
        ),
        "weighted_recall": float(
            sum(r * s for r, s in zip(recalls, supports)) / total_support
        ),
        "weighted_f1": float(
            sum(f * s for f, s in zip(f1s, supports)) / total_support
        ),
        "per_class": per_class,
        "confusion_matrix": cm,
    }


def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: Sequence[str],
    save_path: Path | None = None,
    title: str = "Test Set Confusion Matrix",
):
    """Plot a confusion matrix heatmap using Matplotlib."""
    n = len(class_names)
    if n > 10:
        fig_w = max(14.0, n * 0.45)
        fig, ax = plt.subplots(figsize=(fig_w, fig_w * 0.9))
        tick_fontsize = 7
        cell_fontsize = 6
    else:
        fig, ax = plt.subplots(figsize=(7, 6))
        tick_fontsize = 9
        cell_fontsize = 10

    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)

    ax.set(
        xticks=np.arange(n),
        yticks=np.arange(n),
        xticklabels=class_names,
        yticklabels=class_names,
        title=title,
        ylabel="Actual Label",
        xlabel="Predicted Label",
    )
    ax.tick_params(axis="both", labelsize=tick_fontsize)
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")

    thresh = cm.max() / 2.0 if cm.size else 0.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                format(cm[i, j], "d"),
                ha="center",
                va="center",
                fontsize=cell_fontsize,
                color="white" if cm[i, j] > thresh else "black",
            )

    fig.tight_layout()
    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=150)
    return fig


def save_test_metrics_json(
    metrics: dict[str, Any],
    class_names: Sequence[str],
    output_path: Path = Path("outputs/test_metrics.json"),
) -> Path:
    """Save structured test evaluation metrics and confusion matrix to JSON."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "total_evaluated": metrics["total_evaluated"],
        "class_names": list(class_names),
        "accuracy": metrics["accuracy"],
        "macro_avg": {
            "precision": metrics["macro_precision"],
            "recall": metrics["macro_recall"],
            "f1_score": metrics["macro_f1"],
        },
        "weighted_avg": {
            "precision": metrics["weighted_precision"],
            "recall": metrics["weighted_recall"],
            "f1_score": metrics["weighted_f1"],
        },
        "per_class": metrics["per_class"],
        "confusion_matrix": metrics["confusion_matrix"].tolist(),
    }
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return output_path


def save_classification_report_csv(
    metrics: dict[str, Any],
    output_path: Path = Path("outputs/classification_report.csv"),
) -> Path:
    """Save per-class, macro-average, weighted-average, and accuracy rows to CSV."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    total_support = metrics["total_evaluated"]
    with output_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["class", "precision", "recall", "f1_score", "support"])
        for cls_name, cls_m in metrics["per_class"].items():
            writer.writerow(
                [
                    cls_name,
                    f"{cls_m['precision']:.6f}",
                    f"{cls_m['recall']:.6f}",
                    f"{cls_m['f1_score']:.6f}",
                    cls_m["support"],
                ]
            )
        writer.writerow(
            [
                "macro_avg",
                f"{metrics['macro_precision']:.6f}",
                f"{metrics['macro_recall']:.6f}",
                f"{metrics['macro_f1']:.6f}",
                total_support,
            ]
        )
        writer.writerow(
            [
                "weighted_avg",
                f"{metrics['weighted_precision']:.6f}",
                f"{metrics['weighted_recall']:.6f}",
                f"{metrics['weighted_f1']:.6f}",
                total_support,
            ]
        )
        writer.writerow(
            [
                "accuracy",
                "",
                "",
                f"{metrics['accuracy']:.6f}",
                total_support,
            ]
        )
    return output_path


def evaluate_saved_model(
    model_path: Path = Path("models/leaf_disease_mobilenetv2.keras"),
    class_names_path: Path = Path("models/class_names.json"),
    test_dir: Path = Path("dataset/split/test"),
    batch_size: int = 32,
    metrics_json_path: Path = Path("outputs/test_metrics.json"),
    report_csv_path: Path = Path("outputs/classification_report.csv"),
    cm_png_path: Path = Path("outputs/confusion_matrix.png"),
) -> dict[str, Any]:
    """Evaluate the saved MobileNetV2 model on the held-out test dataset only."""
    import tensorflow as tf

    if not test_dir.exists():
        raise FileNotFoundError(f"Test dataset directory not found: {test_dir}")

    print(f"[1/4] Loading saved model from {model_path}...")
    model, class_names = load_model_and_class_names(model_path, class_names_path)

    print(f"[2/4] Loading test dataset from {test_dir} (no augmentation)...")
    test_ds = tf.keras.utils.image_dataset_from_directory(
        test_dir,
        class_names=class_names,
        label_mode="int",
        color_mode="rgb",
        image_size=IMG_SIZE,
        batch_size=batch_size,
        shuffle=False,
    )

    print("[3/4] Running inference on all test images...")
    y_true: list[int] = []
    y_pred: list[int] = []
    for images, labels in test_ds:
        probs = model.predict(images, verbose=0)
        y_true.extend(labels.numpy().tolist())
        y_pred.extend(np.argmax(probs, axis=1).tolist())

    metrics = compute_classification_metrics(y_true, y_pred, class_names)
    missing_classes = [
        name for name, vals in metrics["per_class"].items() if vals["support"] == 0
    ]
    if missing_classes:
        raise ValueError(f"Classes missing from test set: {missing_classes}")

    print("[4/4] Saving evaluation outputs...")
    save_test_metrics_json(metrics, class_names, metrics_json_path)
    save_classification_report_csv(metrics, report_csv_path)
    fig = plot_confusion_matrix(
        metrics["confusion_matrix"], class_names, save_path=cm_png_path
    )
    plt.close(fig)

    print(f"\nEvaluated images:   {metrics['total_evaluated']}")
    print(f"Overall accuracy:   {metrics['accuracy']:.4f}")
    print(
        f"Macro avg (P/R/F1): {metrics['macro_precision']:.4f} / "
        f"{metrics['macro_recall']:.4f} / {metrics['macro_f1']:.4f}"
    )
    print(
        f"Weighted (P/R/F1):  {metrics['weighted_precision']:.4f} / "
        f"{metrics['weighted_recall']:.4f} / {metrics['weighted_f1']:.4f}"
    )
    print("\nPer-class results:")
    for cls_name, cls_m in metrics["per_class"].items():
        print(
            f"  {cls_name}: precision={cls_m['precision']:.4f}, "
            f"recall={cls_m['recall']:.4f}, f1={cls_m['f1_score']:.4f}, "
            f"support={cls_m['support']}"
        )
    print("\nConfusion matrix (rows=actual, cols=predicted):")
    print(metrics["confusion_matrix"])
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate saved MobileNetV2 model on the held-out test dataset."
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=Path("models/leaf_disease_mobilenetv2.keras"),
    )
    parser.add_argument(
        "--class-names-path", type=Path, default=Path("models/class_names.json")
    )
    parser.add_argument("--test-dir", type=Path, default=Path("dataset/split/test"))
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument(
        "--metrics-json", type=Path, default=Path("outputs/test_metrics.json")
    )
    parser.add_argument(
        "--report-csv", type=Path, default=Path("outputs/classification_report.csv")
    )
    parser.add_argument(
        "--cm-png", type=Path, default=Path("outputs/confusion_matrix.png")
    )
    args = parser.parse_args()

    evaluate_saved_model(
        model_path=args.model_path,
        class_names_path=args.class_names_path,
        test_dir=args.test_dir,
        batch_size=args.batch_size,
        metrics_json_path=args.metrics_json,
        report_csv_path=args.report_csv,
        cm_png_path=args.cm_png,
    )


if __name__ == "__main__":
    main()
