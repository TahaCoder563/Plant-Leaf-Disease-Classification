"""2-epoch augmentation v2 experiment for the 39-class MobileNetV2 model."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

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
    "models/multiclass_39_finetuned/leaf_disease_mobilenetv2_39_ft.keras"
)
START_CLASS_NAMES_PATH = Path("models/multiclass_39_finetuned/class_names.json")
SPLIT_DIR = Path("dataset/all_classes_split")

V2_MODEL_PATH = Path(
    "models/multiclass_39_aug_v2/leaf_disease_mobilenetv2_39_aug_v2.keras"
)
V2_CLASS_NAMES_PATH = Path("models/multiclass_39_aug_v2/class_names.json")
V2_HISTORY_CSV_PATH = Path("outputs/multiclass_39_aug_v2/training_history.csv")


def build_tf_augmentation_layer_v2(seed: int = SEED):
    """Build the improved training-only augmentation block (lighting + framing)."""
    import tensorflow as tf

    return tf.keras.Sequential(
        [
            tf.keras.layers.RandomFlip("horizontal", seed=seed),
            tf.keras.layers.RandomRotation(0.15, seed=seed),
            tf.keras.layers.RandomZoom(0.15, seed=seed),
            tf.keras.layers.RandomTranslation(0.08, 0.08, seed=seed),
            tf.keras.layers.RandomBrightness(0.15, value_range=(0, 255), seed=seed),
            tf.keras.layers.RandomContrast(0.15, value_range=(0, 255), seed=seed),
            tf.keras.layers.RandomSaturation(0.15, value_range=(0, 255), seed=seed),
            tf.keras.layers.RandomHue(0.04, value_range=(0, 255), seed=seed),
        ],
        name="leaf_data_augmentation_v2",
    )


def rebuild_with_augmentation_v2(
    base_ft_model: Any,
    unfreeze_last_n: int = 20,
    seed: int = SEED,
) -> Any:
    """Replace the existing augmentation layer with leaf_data_augmentation_v2."""
    import tensorflow as tf

    inputs = tf.keras.Input(shape=(IMG_SIZE[0], IMG_SIZE[1], 3), name="image_input")
    x = build_tf_augmentation_layer_v2(seed=seed)(inputs)
    x = tf.keras.applications.mobilenet_v2.preprocess_input(x)

    base_model = base_ft_model.get_layer("mobilenetv2_1.00_224")
    x = base_model(x, training=False)
    x = base_ft_model.get_layer("global_avg_pool")(x)
    x = base_ft_model.get_layer("head_dropout")(x)
    outputs = base_ft_model.get_layer("class_predictions")(x)

    new_model = tf.keras.Model(
        inputs=inputs, outputs=outputs, name="mobilenetv2_leaf_cnn_aug_v2"
    )
    unfreeze_top_backbone_layers(new_model, unfreeze_last_n=unfreeze_last_n)
    return new_model


def run_aug_v2_experiment(
    start_model_path: Path = START_MODEL_PATH,
    start_class_names_path: Path = START_CLASS_NAMES_PATH,
    split_dir: Path = SPLIT_DIR,
    epochs: int = 2,
    batch_size: int = 32,
    learning_rate: float = 1e-5,
    seed: int = SEED,
    v2_model_path: Path = V2_MODEL_PATH,
    v2_class_names_path: Path = V2_CLASS_NAMES_PATH,
    v2_history_csv_path: Path = V2_HISTORY_CSV_PATH,
) -> dict[str, Any]:
    """Run 2-epoch training with leaf_data_augmentation_v2 from fine-tuned model."""
    import tensorflow as tf

    v2_model_path.parent.mkdir(parents=True, exist_ok=True)
    v2_history_csv_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"[1/5] Loading starting fine-tuned model from {start_model_path}...")
    loaded_model, class_names = load_model_and_class_names(
        start_model_path, start_class_names_path
    )

    print("[2/5] Replacing augmentation layer with leaf_data_augmentation_v2...")
    model = rebuild_with_augmentation_v2(loaded_model, unfreeze_last_n=20, seed=seed)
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
        raise ValueError("Class order mismatch between saved JSON and train split.")

    imbalance = analyze_class_imbalance(split_dir / "train")
    class_weights = imbalance["balanced_class_weights"]

    checkpoint_cb = tf.keras.callbacks.ModelCheckpoint(
        filepath=str(v2_model_path),
        monitor="val_loss",
        save_best_only=True,
        verbose=1,
    )

    print(f"[4/5] Training aug_v2 for {epochs} epochs (lr={learning_rate}, test excluded)...")
    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=epochs,
        callbacks=[checkpoint_cb],
        class_weight=class_weights,
        verbose=1,
    )

    print(f"[5/5] Saving training history to {v2_history_csv_path}...")
    saved_csv = save_training_history_csv(history.history, v2_history_csv_path)
    if v2_model_path.exists():
        save_class_names(class_names, v2_class_names_path)
    else:
        save_model_and_class_names(model, class_names, v2_model_path, v2_class_names_path)

    return {
        "model_path": v2_model_path,
        "class_names_path": v2_class_names_path,
        "history_csv_path": saved_csv,
        "param_counts": param_counts,
        "history": history.history,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run 2-epoch augmentation v2 experiment for 39-class MobileNetV2."
    )
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()

    run_aug_v2_experiment(
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
