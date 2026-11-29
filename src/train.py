"""Training pipeline for Plant Leaf Disease Classification using MobileNetV2."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any, Mapping, Sequence

from src.model import (
    DEFAULT_CLASS_NAMES,
    build_mobilenetv2_model,
    report_model_summary,
    save_class_names,
    save_model_and_class_names,
)
from src.preprocessing import IMG_SIZE, SEED, load_split_datasets


def build_training_callbacks(
    model_path: Path = Path("models/leaf_disease_mobilenetv2.keras"),
) -> list[Any]:
    """Create EarlyStopping, ModelCheckpoint, and ReduceLROnPlateau callbacks."""
    import tensorflow as tf

    model_path.parent.mkdir(parents=True, exist_ok=True)
    return [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=3,
            restore_best_weights=True,
            verbose=1,
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(model_path),
            monitor="val_loss",
            save_best_only=True,
            verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.2,
            patience=2,
            verbose=1,
        ),
    ]


def save_training_history_csv(
    history_dict: Mapping[str, Sequence[float]],
    output_path: Path = Path("outputs/training_history.csv"),
) -> Path:
    """Save per-epoch training and validation metrics to a CSV file."""
    if not history_dict:
        raise ValueError("Training history dictionary is empty.")

    preferred_order = ["accuracy", "loss", "val_accuracy", "val_loss", "learning_rate"]
    metric_keys = [k for k in preferred_order if k in history_dict]
    metric_keys.extend(k for k in history_dict if k not in metric_keys)

    num_epochs = len(history_dict[metric_keys[0]])
    if num_epochs == 0:
        raise ValueError("Training history contains zero epochs.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", *metric_keys])
        for idx in range(num_epochs):
            row = [idx + 1, *(float(history_dict[k][idx]) for k in metric_keys)]
            writer.writerow(row)

    return output_path


def train_model(
    split_dir: Path = Path("dataset/split"),
    epochs: int = 15,
    batch_size: int = 32,
    learning_rate: float = 0.001,
    seed: int = SEED,
    model_path: Path = Path("models/leaf_disease_mobilenetv2.keras"),
    class_names_path: Path = Path("models/class_names.json"),
    history_csv_path: Path = Path("outputs/training_history.csv"),
) -> dict[str, Any]:
    """Run MobileNetV2 transfer-learning training on train/ and val/ splits only.

    The test split (`dataset/split/test`) is intentionally excluded from training
    and callback-based model selection.
    """
    if epochs < 1 or epochs > 15:
        raise ValueError(f"epochs must be between 1 and 15 (got {epochs}).")

    for required in (split_dir / "train", split_dir / "val"):
        if not required.exists():
            raise FileNotFoundError(f"Required split directory not found: {required}")

    try:
        import tensorflow as tf  # noqa: F401
    except ImportError as exc:
        raise RuntimeError(
            "TensorFlow could not be imported in this environment. "
            "Check Windows Application Control / Smart App Control logs."
        ) from exc

    print(f"[1/5] Loading train and validation datasets from {split_dir}...")
    train_ds, val_ds, _unused_test_ds, class_names = load_split_datasets(
        split_dir=split_dir,
        img_size=IMG_SIZE,
        batch_size=batch_size,
        seed=seed,
        apply_preprocessing=False,
    )
    if class_names != DEFAULT_CLASS_NAMES:
        raise ValueError(
            f"Class mismatch: expected {DEFAULT_CLASS_NAMES}, got {class_names}"
        )
    print(f"      Classes ({len(class_names)}): {class_names}")

    print("[2/5] Building MobileNetV2 transfer-learning model...")
    model, _base_model = build_mobilenetv2_model(
        num_classes=len(class_names),
        img_size=IMG_SIZE,
        learning_rate=learning_rate,
        dropout_rate=0.2,
        base_trainable=False,
        use_augmentation=True,
    )
    param_counts = report_model_summary(model)

    print(f"[3/5] Starting training (max {epochs} epochs; test set excluded)...")
    callbacks = build_training_callbacks(model_path=model_path)
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        callbacks=callbacks,
        verbose=1,
    )

    print(f"[4/5] Saving training history to {history_csv_path}...")
    saved_csv = save_training_history_csv(history.history, history_csv_path)

    print(f"[5/5] Saving class names to {class_names_path}...")
    if model_path.exists():
        save_class_names(class_names, class_names_path)
    else:
        save_model_and_class_names(model, class_names, model_path, class_names_path)

    return {
        "model": model,
        "class_names": class_names,
        "param_counts": param_counts,
        "history": history.history,
        "history_csv_path": saved_csv,
        "model_path": model_path,
        "class_names_path": class_names_path,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train MobileNetV2 on the split PlantVillage tomato dataset."
    )
    parser.add_argument("--split-dir", type=Path, default=Path("dataset/split"))
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument(
        "--model-path",
        type=Path,
        default=Path("models/leaf_disease_mobilenetv2.keras"),
    )
    parser.add_argument(
        "--class-names-path", type=Path, default=Path("models/class_names.json")
    )
    parser.add_argument(
        "--history-csv", type=Path, default=Path("outputs/training_history.csv")
    )
    args = parser.parse_args()

    try:
        result = train_model(
            split_dir=args.split_dir,
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            seed=args.seed,
            model_path=args.model_path,
            class_names_path=args.class_names_path,
            history_csv_path=args.history_csv,
        )
        print(
            f"Training complete. Best model: {result['model_path']} | "
            f"History CSV: {result['history_csv_path']}"
        )
    except Exception as exc:
        print(f"Training aborted: {exc}")
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
