"""MobileNetV2 transfer learning model builder, summary, and artifact helpers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence, Tuple

from src.preprocessing import EXPECTED_CLASSES, IMG_SIZE, build_tf_augmentation_layer

DEFAULT_CLASS_NAMES: list[str] = list(EXPECTED_CLASSES)
DEFAULT_CLASS_TO_INDEX: dict[str, int] = {
    name: idx for idx, name in enumerate(DEFAULT_CLASS_NAMES)
}


def build_mobilenetv2_model(
    num_classes: int = len(DEFAULT_CLASS_NAMES),
    img_size: Tuple[int, int] = IMG_SIZE,
    learning_rate: float = 0.001,
    dropout_rate: float = 0.2,
    base_trainable: bool = False,
    use_augmentation: bool = True,
):
    """Build and compile a MobileNetV2 transfer learning classifier.

    Architecture:
    - Optional training-only data augmentation (horizontal flip, rotation, zoom).
    - MobileNetV2 preprocessing (`preprocess_input` scales [0, 255] -> [-1, 1]).
    - Pretrained MobileNetV2 backbone (ImageNet weights, `include_top=False`),
      frozen initially (`base_model.trainable = False`) to preserve learned visual
      features while training the new classifier head.
    - Classification head: GlobalAveragePooling2D -> Dropout(0.2) -> Dense(4, softmax).
    """
    import tensorflow as tf

    if num_classes < 2:
        raise ValueError(f"Expected at least 2 classes, got {num_classes}.")

    inputs = tf.keras.Input(shape=(img_size[0], img_size[1], 3), name="image_input")
    x = inputs
    if use_augmentation:
        x = build_tf_augmentation_layer()(x)

    # Scale RGB pixel values from [0, 255] to [-1, 1] as expected by MobileNetV2.
    x = tf.keras.applications.mobilenet_v2.preprocess_input(x)

    # Pretrained MobileNetV2 convolutional backbone (feature extractor) without
    # the original 1,000-class ImageNet classification top.
    base_model = tf.keras.applications.MobileNetV2(
        input_shape=(img_size[0], img_size[1], 3),
        include_top=False,
        weights="imagenet",
    )
    # Freeze backbone weights initially so gradients only update the new head.
    base_model.trainable = base_trainable

    # Keep BatchNorm layers in inference mode when the backbone is frozen.
    x = base_model(x, training=base_trainable)

    # Custom classification head for the 4 tomato leaf categories:
    # 1) GlobalAveragePooling2D reduces spatial feature maps to a 1D vector.
    # 2) Dropout(0.2) regularizes the head to reduce overfitting.
    # 3) Dense(num_classes, softmax) outputs class probabilities.
    x = tf.keras.layers.GlobalAveragePooling2D(name="global_avg_pool")(x)
    x = tf.keras.layers.Dropout(dropout_rate, name="head_dropout")(x)
    outputs = tf.keras.layers.Dense(
        num_classes, activation="softmax", name="class_predictions"
    )(x)

    model = tf.keras.Model(inputs=inputs, outputs=outputs, name="mobilenetv2_leaf_cnn")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model, base_model


def report_model_summary(model: Any) -> dict[str, int]:
    """Print model summary and return total, trainable, and non-trainable counts."""
    model.summary()

    trainable_params = int(
        sum(int(w.shape.num_elements()) for w in model.trainable_weights)
    )
    non_trainable_params = int(
        sum(int(w.shape.num_elements()) for w in model.non_trainable_weights)
    )
    total_params = trainable_params + non_trainable_params

    counts = {
        "total_params": total_params,
        "trainable_params": trainable_params,
        "non_trainable_params": non_trainable_params,
    }
    print(
        f"Parameters -> Total: {total_params:,} | "
        f"Trainable: {trainable_params:,} | "
        f"Non-trainable (frozen): {non_trainable_params:,}"
    )
    return counts


def save_class_names(class_names: Sequence[str], output_path: Path) -> None:
    """Save ordered class labels to JSON for consistent Streamlit inference."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(list(class_names), indent=2), encoding="utf-8")


def load_class_names(path: Path) -> list[str]:
    """Load ordered class labels from JSON."""
    return json.loads(path.read_text(encoding="utf-8"))


def save_model_and_class_names(
    model: Any,
    class_names: Sequence[str],
    model_path: Path = Path("models/leaf_disease_mobilenetv2.keras"),
    class_names_path: Path = Path("models/class_names.json"),
) -> None:
    """Save the Keras model file and matching ordered class_names JSON."""
    model_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(model_path)
    save_class_names(class_names, class_names_path)


def load_model_and_class_names(
    model_path: Path = Path("models/leaf_disease_mobilenetv2.keras"),
    class_names_path: Path = Path("models/class_names.json"),
) -> tuple[Any, list[str]]:
    """Load a saved Keras model and its ordered class_names JSON."""
    import tensorflow as tf

    if not model_path.exists():
        raise FileNotFoundError(f"Saved model not found: {model_path}")
    if not class_names_path.exists():
        raise FileNotFoundError(f"Class names file not found: {class_names_path}")

    model = tf.keras.models.load_model(model_path)
    class_names = load_class_names(class_names_path)
    return model, class_names
