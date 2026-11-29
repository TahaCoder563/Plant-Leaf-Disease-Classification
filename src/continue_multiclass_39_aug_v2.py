"""Continue the 39-class Augmentation v2 experiment for up to 6 additional epochs."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from src.evaluate import compute_confusion_matrix
from src.finetune_multiclass_39 import unfreeze_top_backbone_layers
from src.model import (
    load_model_and_class_names,
    report_model_summary,
    save_class_names,
    save_model_and_class_names,
)
from src.preprocessing import IMG_SIZE, SEED, load_split_datasets
from src.train import save_training_history_csv
from src.train_multiclass_39 import analyze_class_imbalance

START_MODEL_PATH = Path(
    "models/multiclass_39_aug_v2/leaf_disease_mobilenetv2_39_aug_v2.keras"
)
START_CLASS_NAMES_PATH = Path("models/multiclass_39_aug_v2/class_names.json")
SPLIT_DIR = Path("dataset/all_classes_split")

CONT_MODEL_PATH = Path(
    "models/multiclass_39_aug_v2_cont/leaf_disease_mobilenetv2_39_aug_v2_cont.keras"
)
CONT_CLASS_NAMES_PATH = Path("models/multiclass_39_aug_v2_cont/class_names.json")
CONT_HISTORY_CSV_PATH = Path(
    "outputs/multiclass_39_aug_v2_cont/training_history.csv"
)
CONT_CONFIG_JSON_PATH = Path(
    "outputs/multiclass_39_aug_v2_cont/experiment_config.json"
)


class ValMacroF1Callback:
    """Keras callback factory wrapper is created dynamically inside TF context."""


def create_val_macro_f1_callback(val_ds: Any, num_classes: int):
    """Return a Keras Callback that logs `val_macro_f1` after each epoch."""
    import tensorflow as tf

    class _MacroF1Callback(tf.keras.callbacks.Callback):
        def on_epoch_end(self, epoch: int, logs: dict[str, Any] | None = None) -> None:
            logs = logs if logs is not None else {}
            y_true, y_pred = [], []
            for images, labels in val_ds:
                probs = self.model.predict(images, verbose=0)
                y_true.extend(labels.numpy().tolist())
                y_pred.extend(np.argmax(probs, axis=1).tolist())
            cm = compute_confusion_matrix(y_true, y_pred, num_classes)
            f1s = []
            for idx in range(num_classes):
                tp = float(cm[idx, idx])
                fp = float(np.sum(cm[:, idx]) - tp)
                fn = float(np.sum(cm[idx, :]) - tp)
                p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
                r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
                f1s.append((2.0 * p * r / (p + r)) if (p + r) > 0 else 0.0)
            macro_f1 = float(np.mean(f1s))
            logs["val_macro_f1"] = macro_f1
            print(f" — val_macro_f1: {macro_f1:.4f}")

    return _MacroF1Callback()


def continue_aug_v2_training(
    start_model_path: Path = START_MODEL_PATH,
    start_class_names_path: Path = START_CLASS_NAMES_PATH,
    split_dir: Path = SPLIT_DIR,
    epochs: int = 6,
    unfreeze_last_n: int = 20,
    batch_size: int = 32,
    learning_rate: float = 5e-6,
    patience: int = 3,
    seed: int = SEED,
    cont_model_path: Path = CONT_MODEL_PATH,
    cont_class_names_path: Path = CONT_CLASS_NAMES_PATH,
    cont_history_csv_path: Path = CONT_HISTORY_CSV_PATH,
    cont_config_json_path: Path = CONT_CONFIG_JSON_PATH,
) -> dict[str, Any]:
    """Continue training from the saved aug_v2 checkpoint for up to 6 epochs."""
    import tensorflow as tf

    if cont_model_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing model: {cont_model_path}")

    cont_model_path.parent.mkdir(parents=True, exist_ok=True)
    cont_history_csv_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"[1/5] Loading existing aug_v2 checkpoint from {start_model_path}...")
    model, class_names = load_model_and_class_names(
        start_model_path, start_class_names_path
    )

    layer_names = [l.name for l in model.layers]
    if "leaf_data_augmentation_v2" not in layer_names:
        raise ValueError(
            f"Expected 'leaf_data_augmentation_v2' in model layers, got {layer_names}"
        )

    print(
        f"[2/5] Verifying last {unfreeze_last_n} non-BN backbone layers trainable "
        f"and recompiling with Adam(lr={learning_rate})..."
    )
    base_model = unfreeze_top_backbone_layers(model, unfreeze_last_n=unfreeze_last_n)
    bn_trainable = [
        l.name
        for l in base_model.layers
        if isinstance(l, tf.keras.layers.BatchNormalization) and l.trainable
    ]
    if bn_trainable:
        raise RuntimeError(f"BatchNormalization layers unexpectedly trainable: {bn_trainable}")

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    param_counts = report_model_summary(model)

    print(f"[3/5] Loading train and validation splits from {split_dir} (test excluded)...")
    train_ds, val_ds, _unused_test_ds, loaded_classes = load_split_datasets(
        split_dir=split_dir,
        img_size=IMG_SIZE,
        batch_size=batch_size,
        seed=seed,
        apply_preprocessing=False,
    )
    if loaded_classes != class_names:
        raise ValueError("Class order mismatch between saved JSON and train split.")

    imbalance = analyze_class_imbalance(split_dir / "train")
    class_weights = imbalance["balanced_class_weights"]

    config_payload = {
        "starting_checkpoint": str(start_model_path),
        "output_checkpoint": str(cont_model_path),
        "epochs_max": epochs,
        "unfreeze_last_n_non_bn": unfreeze_last_n,
        "batch_norm_frozen": True,
        "optimizer": "Adam",
        "learning_rate": learning_rate,
        "loss": "sparse_categorical_crossentropy",
        "batch_size": batch_size,
        "seed": seed,
        "early_stopping": {
            "monitor": "val_loss",
            "patience": patience,
            "restore_best_weights": True,
        },
        "model_checkpoint": {
            "monitor": "val_loss",
            "save_best_only": True,
        },
        "class_weights_enabled": True,
        "param_counts": param_counts,
        "augmentation_layers": [
            l.name for l in model.get_layer("leaf_data_augmentation_v2").layers
        ],
    }
    cont_config_json_path.write_text(
        json.dumps(config_payload, indent=2), encoding="utf-8"
    )

    callbacks = [
        create_val_macro_f1_callback(val_ds, num_classes=len(class_names)),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(cont_model_path),
            monitor="val_loss",
            save_best_only=True,
            verbose=1,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=patience,
            restore_best_weights=True,
            verbose=1,
        ),
    ]

    print(f"[4/5] Continuing training for up to {epochs} epochs...")
    t0 = time.perf_counter()
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        callbacks=callbacks,
        class_weight=class_weights,
        verbose=1,
    )
    elapsed_sec = time.perf_counter() - t0

    print(f"[5/5] Saving training history to {cont_history_csv_path}...")
    saved_csv = save_training_history_csv(history.history, cont_history_csv_path)
    if cont_model_path.exists():
        save_class_names(class_names, cont_class_names_path)
    else:
        save_model_and_class_names(model, class_names, cont_model_path, cont_class_names_path)

    best_epoch = int(np.argmin(history.history["val_loss"])) + 1
    config_payload["elapsed_seconds"] = round(elapsed_sec, 2)
    config_payload["best_epoch"] = best_epoch
    config_payload["best_val_loss"] = float(min(history.history["val_loss"]))
    config_payload["best_val_accuracy"] = float(max(history.history["val_accuracy"]))
    cont_config_json_path.write_text(
        json.dumps(config_payload, indent=2), encoding="utf-8"
    )

    print(
        f"Continuation complete in {elapsed_sec / 60:.2f} min. "
        f"Best epoch (val_loss): {best_epoch}"
    )
    return {
        "cont_model_path": cont_model_path,
        "cont_class_names_path": cont_class_names_path,
        "cont_history_csv_path": saved_csv,
        "cont_config_json_path": cont_config_json_path,
        "elapsed_seconds": elapsed_sec,
        "best_epoch": best_epoch,
        "history": history.history,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Continue 39-class Augmentation v2 experiment for up to 6 epochs."
    )
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--learning-rate", type=float, default=5e-6)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    continue_aug_v2_training(
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        patience=args.patience,
        batch_size=args.batch_size,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
