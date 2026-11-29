"""Fine-tuning pipeline for the 39-class MobileNetV2 PlantVillage model."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from src.model import (
    load_model_and_class_names,
    report_model_summary,
    save_class_names,
    save_model_and_class_names,
)
from src.preprocessing import IMG_SIZE, SEED, load_split_datasets
from src.train import save_training_history_csv
from src.train_multiclass_39 import analyze_class_imbalance

BASE_MODEL_PATH = Path("models/multiclass_39/leaf_disease_mobilenetv2_39.keras")
BASE_CLASS_NAMES_PATH = Path("models/multiclass_39/class_names.json")
SPLIT_DIR = Path("dataset/all_classes_split")

FT_MODEL_PATH = Path("models/multiclass_39_finetuned/leaf_disease_mobilenetv2_39_ft.keras")
FT_CLASS_NAMES_PATH = Path("models/multiclass_39_finetuned/class_names.json")
FT_HISTORY_CSV_PATH = Path("outputs/multiclass_39_finetuned/training_history.csv")


def unfreeze_top_backbone_layers(model: Any, unfreeze_last_n: int = 20) -> Any:
    """Unfreeze the last N layers of MobileNetV2 while keeping BatchNorm frozen."""
    import tensorflow as tf

    base_model = model.get_layer("mobilenetv2_1.00_224")
    base_model.trainable = True

    for layer in base_model.layers[:-unfreeze_last_n]:
        layer.trainable = False

    for layer in base_model.layers[-unfreeze_last_n:]:
        if isinstance(layer, tf.keras.layers.BatchNormalization):
            layer.trainable = False
        else:
            layer.trainable = True

    return base_model


def finetune_39_class_model(
    base_model_path: Path = BASE_MODEL_PATH,
    base_class_names_path: Path = BASE_CLASS_NAMES_PATH,
    split_dir: Path = SPLIT_DIR,
    unfreeze_last_n: int = 20,
    epochs: int = 2,
    batch_size: int = 32,
    learning_rate: float = 1e-5,
    seed: int = SEED,
    ft_model_path: Path = FT_MODEL_PATH,
    ft_class_names_path: Path = FT_CLASS_NAMES_PATH,
    ft_history_csv_path: Path = FT_HISTORY_CSV_PATH,
) -> dict[str, Any]:
    """Load baseline 39-class model, unfreeze top 20 non-BN layers, and fine-tune."""
    import tensorflow as tf

    if not base_model_path.exists():
        raise FileNotFoundError(f"Baseline model not found: {base_model_path}")
    if not base_class_names_path.exists():
        raise FileNotFoundError(f"Baseline class names not found: {base_class_names_path}")

    ft_model_path.parent.mkdir(parents=True, exist_ok=True)
    ft_history_csv_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"[1/5] Loading baseline model from {base_model_path}...")
    model, class_names = load_model_and_class_names(base_model_path, base_class_names_path)

    print(
        f"[2/5] Unfreezing last {unfreeze_last_n} backbone layers "
        "(keeping all BatchNormalization layers frozen)..."
    )
    unfreeze_top_backbone_layers(model, unfreeze_last_n=unfreeze_last_n)
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    param_counts = report_model_summary(model)

    print(f"[3/5] Loading train and validation splits from {split_dir}...")
    train_ds, val_ds, _unused_test_ds, loaded_classes = load_split_datasets(
        split_dir=split_dir,
        img_size=IMG_SIZE,
        batch_size=batch_size,
        seed=seed,
        apply_preprocessing=False,
    )
    if loaded_classes != class_names:
        raise ValueError("Class order mismatch between baseline JSON and train split.")

    imbalance = analyze_class_imbalance(split_dir / "train")
    class_weights = imbalance["balanced_class_weights"]

    checkpoint_cb = tf.keras.callbacks.ModelCheckpoint(
        filepath=str(ft_model_path),
        monitor="val_loss",
        save_best_only=True,
        verbose=1,
    )

    print(f"[4/5] Fine-tuning for {epochs} epochs (lr={learning_rate}, test set excluded)...")
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        callbacks=[checkpoint_cb],
        class_weight=class_weights,
        verbose=1,
    )

    print(f"[5/5] Saving fine-tuning history to {ft_history_csv_path}...")
    saved_csv = save_training_history_csv(history.history, ft_history_csv_path)
    if ft_model_path.exists():
        save_class_names(class_names, ft_class_names_path)
    else:
        save_model_and_class_names(model, class_names, ft_model_path, ft_class_names_path)

    return {
        "ft_model_path": ft_model_path,
        "ft_class_names_path": ft_class_names_path,
        "ft_history_csv_path": saved_csv,
        "param_counts": param_counts,
        "history": history.history,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fine-tune the 39-class MobileNetV2 model (last 20 layers, 2 epochs)."
    )
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--unfreeze-last-n", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    finetune_39_class_model(
        unfreeze_last_n=args.unfreeze_last_n,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
