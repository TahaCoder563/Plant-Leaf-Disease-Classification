"""Separate 39-class MobileNetV2 training pipeline for PlantVillage."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from src.dataset_utils import is_image_file
from src.model import (
    build_mobilenetv2_model,
    report_model_summary,
    save_class_names,
    save_model_and_class_names,
)
from src.preprocessing import IMG_SIZE, SEED, load_split_datasets
from src.train import build_training_callbacks, save_training_history_csv

DEFAULT_SPLIT_DIR = Path("dataset/all_classes_split")
DEFAULT_MODEL_PATH = Path("models/multiclass_39/leaf_disease_mobilenetv2_39.keras")
DEFAULT_CLASS_NAMES_PATH = Path("models/multiclass_39/class_names.json")
DEFAULT_HISTORY_CSV_PATH = Path("outputs/multiclass_39/training_history.csv")


def analyze_class_imbalance(
    train_dir: Path = DEFAULT_SPLIT_DIR / "train",
) -> dict[str, Any]:
    """Compute per-class counts, imbalance ratio, and balanced class weights."""
    class_dirs = sorted([d for d in train_dir.iterdir() if d.is_dir()])
    counts = {
        d.name: len([p for p in d.rglob("*") if is_image_file(p)])
        for d in class_dirs
    }
    if not counts:
        raise ValueError(f"No class folders found in {train_dir}")

    total = sum(counts.values())
    num_classes = len(counts)
    min_cls = min(counts.items(), key=lambda x: x[1])
    max_cls = max(counts.items(), key=lambda x: x[1])
    class_weights = {
        idx: total / (num_classes * cnt)
        for idx, (_, cnt) in enumerate(counts.items())
    }
    return {
        "num_classes": num_classes,
        "total_train_images": total,
        "smallest_class": {"name": min_cls[0], "train_count": min_cls[1]},
        "largest_class": {"name": max_cls[0], "train_count": max_cls[1]},
        "imbalance_ratio": round(max_cls[1] / max(min_cls[1], 1), 2),
        "class_counts": counts,
        "balanced_class_weights": class_weights,
    }


def verify_39_class_setup(
    split_dir: Path = DEFAULT_SPLIT_DIR,
    batch_size: int = 32,
    learning_rate: float = 0.001,
    seed: int = SEED,
) -> dict[str, Any]:
    """Verify 39-class dataset loading, model architecture, and class imbalance."""
    train_ds, val_ds, test_ds, class_names = load_split_datasets(
        split_dir=split_dir,
        img_size=IMG_SIZE,
        batch_size=batch_size,
        seed=seed,
        apply_preprocessing=False,
    )
    if len(class_names) != 39:
        raise ValueError(f"Expected 39 classes, found {len(class_names)}.")

    assert train_ds is not None and val_ds is not None and test_ds is not None
    model, _base_model = build_mobilenetv2_model(
        num_classes=len(class_names),
        img_size=IMG_SIZE,
        learning_rate=learning_rate,
        dropout_rate=0.2,
        base_trainable=False,
        use_augmentation=True,
    )
    param_counts = report_model_summary(model)
    imbalance = analyze_class_imbalance(split_dir / "train")

    return {
        "class_names": class_names,
        "param_counts": param_counts,
        "imbalance": imbalance,
        "model": model,
        "train_ds": train_ds,
        "val_ds": val_ds,
    }


def train_39_class_model(
    split_dir: Path = DEFAULT_SPLIT_DIR,
    epochs: int = 15,
    batch_size: int = 32,
    learning_rate: float = 0.001,
    seed: int = SEED,
    use_class_weights: bool = True,
    model_path: Path = DEFAULT_MODEL_PATH,
    class_names_path: Path = DEFAULT_CLASS_NAMES_PATH,
    history_csv_path: Path = DEFAULT_HISTORY_CSV_PATH,
) -> dict[str, Any]:
    """Train the 39-class MobileNetV2 model on train/ and val/ splits only."""
    setup = verify_39_class_setup(
        split_dir=split_dir,
        batch_size=batch_size,
        learning_rate=learning_rate,
        seed=seed,
    )
    model = setup["model"]
    class_names = setup["class_names"]
    train_ds = setup["train_ds"]
    val_ds = setup["val_ds"]

    class_weight_arg = (
        setup["imbalance"]["balanced_class_weights"] if use_class_weights else None
    )
    callbacks = build_training_callbacks(model_path=model_path)

    print(
        f"Starting 39-class training (max {epochs} epochs, "
        f"class_weights={use_class_weights}, test set excluded)..."
    )
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        callbacks=callbacks,
        class_weight=class_weight_arg,
        verbose=1,
    )

    saved_csv = save_training_history_csv(history.history, history_csv_path)
    if model_path.exists():
        save_class_names(class_names, class_names_path)
    else:
        save_model_and_class_names(model, class_names, model_path, class_names_path)

    return {
        "model_path": model_path,
        "class_names_path": class_names_path,
        "history_csv_path": saved_csv,
        "param_counts": setup["param_counts"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prepare or train the 39-class MobileNetV2 PlantVillage model."
    )
    parser.add_argument("--split-dir", type=Path, default=DEFAULT_SPLIT_DIR)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--no-class-weights", action="store_true")
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Verify 39-class loading, model summary, and imbalance without training.",
    )
    args = parser.parse_args()

    if args.check_only:
        res = verify_39_class_setup(
            split_dir=args.split_dir,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            seed=args.seed,
        )
        imb = res["imbalance"]
        print(f"CLASSES_LOADED: {len(res['class_names'])}")
        print("IMBALANCE_SUMMARY:", json.dumps({
            "smallest_class": imb["smallest_class"],
            "largest_class": imb["largest_class"],
            "imbalance_ratio": imb["imbalance_ratio"],
            "total_train_images": imb["total_train_images"],
        }, indent=2))
        return

    train_39_class_model(
        split_dir=args.split_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        seed=args.seed,
        use_class_weights=not args.no_class_weights,
    )


if __name__ == "__main__":
    main()
